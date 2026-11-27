import io
import json
import math
import concurrent.futures
from http.server import BaseHTTPRequestHandler
import requests
from PIL import Image

DEFAULT_API_KEY = "AIzaSyBNsrbH9bDaPe4yONjlQDveAViiB6X6iP4"


def fetch_drive_files(folder_id: str, api_key: str):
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


def extract_visual_vector(file_obj: dict):
    """Ekstrak vektor fitur warna & pencahayaan spasial (grid 4x4 x 3 channel = 48-dim) yang dinormalisasi."""
    thumb_link = file_obj.get("thumbnailLink")
    if not thumb_link:
        return file_obj["id"], None

    img_url = thumb_link.replace("=s220", "=s200")
    try:
        resp = requests.get(img_url, timeout=8)
        img = Image.open(io.BytesIO(resp.content)).convert("RGB").resize((64, 64))
        pixels = list(img.getdata())  # 4096 tuple (R, G, B)

        # Grid 4x4 -> tiap sel berukuran 16x16 piksel
        vec = []
        for gy in range(4):
            for gx in range(4):
                r_sum = g_sum = b_sum = 0.0
                for py in range(gy * 16, (gy + 1) * 16):
                    row_offset = py * 64
                    for px in range(gx * 16, (gx + 1) * 16):
                        r, g, b = pixels[row_offset + px]
                        r_sum += r
                        g_sum += g
                        b_sum += b
                count = 256.0 * 255.0
                vec.extend([r_sum / count, g_sum / count, b_sum / count])

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return file_obj["id"], vec
    except Exception:
        return file_obj["id"], None


def cosine_distance(u, v):
    dot = sum(a * b for a, b in zip(u, v))
    dot = max(-1.0, min(1.0, dot))
    return 1.0 - dot


def solve_max_min_diversity(dist_matrix, k: int):
    """Farthest-First Traversal / Max-Min Diversity heuristic."""
    n = len(dist_matrix)
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []

    # Cari pasangan paling berjauhan sebagai titik awal
    best_pair = (0, 1)
    best_dist = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            if dist_matrix[i][j] > best_dist:
                best_dist = dist_matrix[i][j]
                best_pair = (i, j)

    selected = [best_pair[0]]
    if k > 1 and best_pair[1] not in selected:
        selected.append(best_pair[1])

    while len(selected) < k:
        best_candidate = None
        best_min_dist = -1.0
        for idx in range(n):
            if idx in selected:
                continue
            min_d = min(dist_matrix[idx][s] for s in selected)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_candidate = idx
        if best_candidate is None:
            break
        selected.append(best_candidate)

    return selected


def assign_moment_groups(dist_matrix, k: int):
    """Kelompokkan foto ke k momen berdasarkan kedekatan jarak visual ke seed terpilih."""
    n = len(dist_matrix)
    if k <= 0 or n == 0:
        return [1] * n
    seeds = solve_max_min_diversity(dist_matrix, min(k, n))
    labels = []
    for i in range(n):
        nearest_seed_pos = min(
            range(len(seeds)), key=lambda pos: dist_matrix[i][seeds[pos]]
        )
        labels.append(nearest_seed_pos + 1)
    return labels


class handler(BaseHTTPRequestHandler):
    def _set_headers(self, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(204)

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))

            folder_id = payload.get("folder_id")
            api_key = payload.get("api_key") or DEFAULT_API_KEY
            prefilter_count = int(payload.get("prefilter_count", 20))

            if not folder_id:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "folder_id wajib diisi"}).encode("utf-8"))
                return

            files = fetch_drive_files(folder_id, api_key)
            if not files:
                self._set_headers(404)
                self.wfile.write(
                    json.dumps({"error": "Folder ini kosong atau tidak berisi file gambar."}).encode("utf-8")
                )
                return

            vectors_map = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                futures = [executor.submit(extract_visual_vector, f) for f in files]
                for fut in concurrent.futures.as_completed(futures):
                    fid, vec = fut.result()
                    if vec is not None:
                        vectors_map[fid] = vec

            valid_files = [f for f in files if f["id"] in vectors_map]
            n_valid = len(valid_files)
            if n_valid == 0:
                self._set_headers(500)
                self.wfile.write(
                    json.dumps({"error": "Gagal memproses thumbnail gambar dari Drive."}).encode("utf-8")
                )
                return

            vectors = [vectors_map[f["id"]] for f in valid_files]
            dist_matrix = [
                [cosine_distance(vectors[i], vectors[j]) for j in range(n_valid)]
                for i in range(n_valid)
            ]

            k = min(prefilter_count, n_valid)
            selected_idx = solve_max_min_diversity(dist_matrix, k)
            selected_set = set(selected_idx)
            moment_labels = assign_moment_groups(dist_matrix, k)

            result_files = []
            for idx, f in enumerate(valid_files):
                f_copy = dict(f)
                f_copy["is_prefilter"] = idx in selected_set
                f_copy["moment_group"] = moment_labels[idx]
                result_files.append(f_copy)

            self._set_headers(200)
            self.wfile.write(
                json.dumps({
                    "total_files": len(files),
                    "prefilter_count": len(selected_idx),
                    "files": result_files,
                }).encode("utf-8")
            )

        except Exception as e:
            self._set_headers(500)
            self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))