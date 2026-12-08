import io
import concurrent.futures
import requests
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

import torch
import torchvision.models as models
from sklearn.metrics.pairwise import cosine_distances
from sklearn.cluster import AgglomerativeClustering

app = Flask(__name__)
CORS(app)

DEFAULT_API_KEY = "AIzaSyBNsrbH9bDaPe4yONjlQDveAViiB6X6iP4"

# ==========================================
# PARAMETER EKSPERIMEN CLUSTERING (SILAKAN DI-TWEAK)
# ==========================================
# Ambang batas jarak cosine antar klaster (0.0 - 2.0):
# - Semakin KECIL (misal 0.25 - 0.35): klaster makin banyak & ketat (foto harus sangat mirip untuk masuk 1 momen).
# - Semakin BESAR (misal 0.45 - 0.65): klaster makin sedikit & longgar (pose/angle agak beda tetap digabung 1 momen).
DISTANCE_THRESHOLD = 0.42

# Linkage: 'average', 'complete', atau 'single' (untuk metric='precomputed')
LINKAGE_METHOD = "average"


# ==========================================
# 1. INISIALISASI MODEL MACHINE LEARNING
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights)
model.classifier = torch.nn.Identity()
model = model.to(device)
model.eval()

preprocess = weights.transforms()


def fetch_drive_files(folder_id, api_key):
    """Mengambil seluruh daftar file gambar dari Google Drive API."""
    all_files = []
    next_page_token = None

    while True:
        url = (
            f"https://www.googleapis.com/drive/v3/files?"
            f"q='{folder_id}'+in+parents+and+mimeType+contains+'image/'&trashed=false"
            f"&pageSize=100&fields=nextPageToken,files(id,name,thumbnailLink)"
            f"&key={api_key}"
        )
        if next_page_token:
            url += f"&pageToken={next_page_token}"

        res = requests.get(url, timeout=15)
        data = res.json()

        if "error" in data:
            err_code = data["error"].get("code", "")
            err_msg = data["error"].get("message", "Gagal mengakses Google Drive")
            raise ValueError(f"Google API Error ({err_code}): {err_msg}")

        files = data.get("files", [])
        all_files.extend(files)
        next_page_token = data.get("nextPageToken")
        if not next_page_token:
            break

    return all_files


def extract_single_embedding(file_obj):
    """Mengunduh thumbnail foto dan mengubahnya menjadi vektor fitur (embedding)."""
    thumb_link = file_obj.get("thumbnailLink")
    if not thumb_link:
        return file_obj["id"], None

    img_url = thumb_link.replace("=s220", "=s300")
    try:
        resp = requests.get(img_url, timeout=10)
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        input_tensor = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            embedding = model(input_tensor).cpu().numpy().flatten()

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return file_obj["id"], embedding
    except Exception:
        return file_obj["id"], None


def cluster_and_pick_representatives(dist_matrix, distance_threshold=0.42, linkage="average"):
    """
    Melakukan clustering pada matriks jarak cosine lalu memilih 1 foto perwakilan
    (medoid) dari tiap klaster tanpa algoritma optimisasi.
    """
    n = dist_matrix.shape[0]
    if n == 0:
        return np.array([], dtype=int), set()
    if n == 1:
        return np.array([0], dtype=int), {0}

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="precomputed",
        linkage=linkage,
    )
    labels = clustering.fit_predict(dist_matrix)

    representative_indices = set()
    unique_labels = np.unique(labels)

    for lbl in unique_labels:
        cluster_idx = np.where(labels == lbl)[0]
        if len(cluster_idx) == 1:
            representative_indices.add(int(cluster_idx[0]))
        else:
            # Pilih medoid: anggota klaster dengan rata-rata jarak terkecil ke anggota lain di klaster yang sama
            sub_dist = dist_matrix[np.ix_(cluster_idx, cluster_idx)]
            mean_dists = np.mean(sub_dist, axis=1)
            best_local = int(np.argmin(mean_dists))
            representative_indices.add(int(cluster_idx[best_local]))

    return labels, representative_indices


@app.route("/api/prefilter", methods=["POST"])
def prefilter_photos():
    payload = request.json or {}
    folder_id = payload.get("folder_id")
    api_key = payload.get("api_key") or DEFAULT_API_KEY

    if not folder_id:
        return jsonify({"error": "folder_id wajib diisi"}), 400

    try:
        files = fetch_drive_files(folder_id, api_key)
        if not files:
            return jsonify({"error": "Folder ini kosong atau tidak berisi file gambar."}), 404

        embeddings_map = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(extract_single_embedding, f) for f in files]
            for future in concurrent.futures.as_completed(futures):
                fid, emb = future.result()
                if emb is not None:
                    embeddings_map[fid] = emb

        valid_files = [f for f in files if f["id"] in embeddings_map]
        n_valid = len(valid_files)

        if n_valid == 0:
            return jsonify({"error": "Gagal memproses thumbnail gambar dari Drive."}), 500

        # 1. Ekstrak Cosine Distance Matrix
        feature_matrix = np.array([embeddings_map[f["id"]] for f in valid_files])
        dist_matrix = cosine_distances(feature_matrix)

        # 2. Clustering langsung di atas Cosine Matrix + ambil 1 wakil per momen
        moment_labels, selected_set = cluster_and_pick_representatives(
            dist_matrix,
            distance_threshold=DISTANCE_THRESHOLD,
            linkage=LINKAGE_METHOD,
        )

        num_clusters = int(len(np.unique(moment_labels)))
        print(
            f"[CLUSTERING-ONLY] n_valid={n_valid}, threshold={DISTANCE_THRESHOLD}, "
            f"linkage={LINKAGE_METHOD}, clusters/selected={num_clusters}"
        )

        result_files = []
        for idx, f in enumerate(valid_files):
            f_copy = dict(f)
            f_copy["is_prefilter"] = idx in selected_set
            f_copy["moment_group"] = int(moment_labels[idx]) + 1
            result_files.append(f_copy)

        return jsonify({
            "total_files": len(files),
            "prefilter_count": len(selected_set),
            "distance_threshold": DISTANCE_THRESHOLD,
            "linkage": LINKAGE_METHOD,
            "files": result_files
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)