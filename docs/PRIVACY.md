# Privacy and data handling

WD Hydrus Tagger is designed to run **on your machine** (or your LAN) and talk to **your** Hydrus Client API. There is no built-in analytics, crash reporting, or third-party telemetry.

## What stays local

| Data | Where |
|------|--------|
| Image bytes for tagging | Fetched from Hydrus → inferred in memory → discarded after the batch |
| WD ONNX inference | On-host ONNX Runtime (CPU/CUDA/ROCm/DirectML) |
| Face 512-d embeddings | SQLite file (`face_embeddings_db_path`) — never uploaded by this app |
| Face clustering | scikit-learn on-host |
| Web UI | Static files served by the same FastAPI process (`BASE = ''`, same-origin API) |
| Hydrus API key in browser | `localStorage` key `wd-hydrus-connection` on **your** browser only |

## What leaves your machine

| Destination | When | What is sent |
|-------------|------|----------------|
| **Hydrus Client API** | Always (core function) | Configured `hydrus_api_url` — metadata, thumbnails/files, tag add/remove. Stays on your network unless you point Hydrus at a remote host. |
| **Hugging Face Hub** | WD model download/verify only | ONNX + label CSV for SmilingWolf WD14 models (`huggingface-hub`). Optional `check_remote` revision check. **Face models do not use Hugging Face.** |
| **InsightFace / GitHub releases** | First face model download | `buffalo_l` pack via InsightFace’s downloader (GitHub releases). One-time unless you delete the cache. |
| **Package indexes** | `pip install` only | PyPI or vendor wheels (e.g. AMD MIGraphX index) — not used at runtime. |

No other outbound calls are made during normal tagging or face runs.

## Configuration exposure

- `GET /api/config` masks `hydrus_api_key` (prefix/suffix only).
- `GET /api/face/status` may include local `model_path` and ONNX provider names (paths on disk).
- Default bind is `0.0.0.0:8199` in examples — **any device on your LAN can reach the API** unless you use `127.0.0.1` or a firewall.
- CORS allows all origins (`allow_origins=["*"]`) for LAN convenience; combine with network isolation if the host is multi-user.
- Prometheus metrics at `/metrics` on the same port (local scraping only unless exposed).

## Recommendations

1. Keep Hydrus and the tagger on localhost or a trusted LAN; use `host: 127.0.0.1` if you do not need remote browsers.
2. Treat the Hydrus API key like a password; avoid committing `config.yaml` to git.
3. Use a dedicated Hydrus tag service for face markers (`person:p#`) separate from production character tags.
4. Back up `face_embeddings.db` / `face_data/` if you care about person clustering history — it is not stored in Hydrus.

## What this app does *not* do

- Send images, embeddings, or tags to the WD Hydrus Tagger authors or any cloud ML API.
- Phone home, use Sentry/GA, or embed third-party scripts in the UI.
- Train models on your library (inference-only).
