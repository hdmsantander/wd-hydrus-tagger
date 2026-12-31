# Release & Migration Notes — `v0.2.0` / `v0.2.1`

`v0.2.1` adds the formalized multi-wave engineering backlog and hardware optimization baseline ([BACKLOG.md](BACKLOG.md)) onto `main` — locking in the three-service Hydrus architecture (`my tags` / `tagger` / `ai faces` with `ai faces` as the canonical detected-face marker), RDNA 3 ROCm/MIGraphX + split NVMe/HDD tuning targets, and the sequenced supervised model-training roadmap — right after the `v0.2.0` baseline release (`bd49d34`).

`v0.2.0` unifies all prior feature work (`docker-migration`, `feat/ai-face-tagging`, `cursor/amd-gpu-provider-autodetect-4408`, and `chore/housekeeping-v-1`) onto `main`, applies P0/P1 reliability and hygiene fixes, migrates the live face embeddings database into `./face_data/`, and extracts `hydrus-web` into an independent Linux service.

---

## 1. Standalone `hydrus-web` Linux Service Extraction

The bundled `hydrus-web` container, Compose profile (`--profile hydrus-web`), custom bridge network (`hydrus_net`), wrapper Dockerfile (`docker/hydrus-web/Dockerfile`), and coupling helpers (`./start.sh docker-run-all`, `./start.sh run-native-web`) have been **removed** from `wd-hydrus-tagger`.

- **New location:** `/home/fabian/Documentos/Software/Hydrus web/`
- **Runner:** Option B — Docker Compose managed by a `systemd --user` unit (`systemd/hydrus-web.service`)
- **Files created in `/home/fabian/Documentos/Software/Hydrus web/`:**
  - `docker-compose.yml` (pulls `ghcr.io/floogulinc/hydrus-web` directly; `restart: "no"` so systemd owns lifecycle; binds `127.0.0.1:8080:80`)
  - `.env.example` (`HYDRUS_WEB_IMAGE`, `HYDRUS_WEB_TAG`, `HYDRUS_WEB_BIND`, `HYDRUS_WEB_PORT`)
  - `systemd/hydrus-web.service` (`systemd --user` unit with `RequiresMountsFor=` and quoted path handling)
  - `hydrus-web.sh` (`start`, `stop`, `restart`, `status`, `logs`, `update`, `smoke`, `install-service`, `uninstall-service`)
  - `README.md` (install, `loginctl enable-linger`, Secure Context / LAN TLS notes)

### Activate the Standalone `hydrus-web` Service

```bash
cd "/home/fabian/Documentos/Software/Hydrus web"
./hydrus-web.sh install-service
systemctl --user enable --now hydrus-web
./hydrus-web.sh smoke
```

### Tagger Integration (Unchanged UX)

`wd-hydrus-tagger` keeps clean optional link support without owning the container:
- `config.yaml`: `hydrus_web_url: 'http://127.0.0.1:8080'`
- Or **Settings → Hydrus web URL**
- Or env override: `HYDRUS_WEB_URL=http://127.0.0.1:8080`

---

## 2. Live Face Embeddings Database Migration & Incident Record

### Migration Details (Verified Byte-for-Byte)

- **Old path:** `./face_embeddings.db` (removed only after SHA-256 verification)
- **New path:** `./face_data/face_embeddings.db` (matches `AppConfig.face_embeddings_db_path`, `config.example.yaml`, and Docker `./face_data` mount)
- **Verified backup:** `./face_data/backups/face_embeddings.db.pre-v0.2.0.bak`
- **File size:** `134,045,696` bytes (`128 MiB`)
- **SHA-256 checksum (backup & migrated copy identical):**
  `d92faa60c4a4a666a1a8f6d401a96fab9289359e77e5c6b89c5625d726760bf9`
- **`config.yaml` updated:**
  `face_embeddings_db_path: ./face_embeddings.db` → `face_embeddings_db_path: ./face_data/face_embeddings.db`
- **Timestamp:** `2026-12-28T19:03` (local)

### Rollback

```bash
# Stop the tagger first, then:
cp -p ./face_data/backups/face_embeddings.db.pre-v0.2.0.bak ./face_embeddings.db
# Revert face_embeddings_db_path in config.yaml to ./face_embeddings.db if desired.
```

### Important Incident Note — Pre-existing `tests/conftest.py` Isolation Bug (FIXED in `v0.2.0`)

Before `v0.2.0`, `tests/conftest.py` isolated `models_dir` and `WD_TAGGER_CONFIG_PATH` during `pytest`, **but did not isolate `face_embeddings_db_path`**. As a result, running the full `pytest` suite (both historically and during the pre-release audit on `2026-12-28 18:37:17`) executed `POST /api/face/reset` and `test_face_progress.py` against the live `./face_embeddings.db`:

- **Preserved intact:** All **31,874 real face embeddings** (`length(file_hash) == 64`).
- **Affected:**
  - `persons` table was reset to **`0` rows** (previously `867` clusters; `person_id` set to `NULL` on existing faces).
  - **19 dummy test rows** with `file_hash = 'deadbeef'` exist (18 historical from prior test runs + 1 from the 2026-12-28 audit run; total rows = `31,893`).
- **Root cause fixed in `v0.2.0`:** `tests/conftest.py` now isolates `face_embeddings_db_path`, `face_models_dir`, and `ort_profile_dir` inside `tmp_path` (with a regression test preventing future drift).

### Recovery Steps (Once Hydrus Is Running)

1. Optionally run **Clean DB** (`POST /api/face/clean`) in the **Face tagging** panel — `v0.2.0` fixed the `clean_orphans` batch-error data-loss bug, so failed Hydrus batches will never delete embeddings. That will safely remove the 19 dummy `'deadbeef'` rows.
2. Run **Recognize persons** (`POST /api/face/recognize`) to re-cluster the 31,874 preserved embeddings and rebuild the `persons` table (or restore an older external backup if you maintain one outside the repo).

---

## 3. Key Fixes & Hygiene Included in `v0.2.0`

### Security / Hygiene / Packaging
- Removed tracked `.coverage`, `config.yaml.bak` (backup-leak risk), and personal `commit.sh`; tracked `docs/PRIVACY.md`.
- Removed obsolete local clutter: `.docker-rocm-deps/`, `error`, and legacy `hydrustagger/` venv.
- Hardened `.gitignore` and `.dockerignore` (preventing `face_embeddings.db`, `face_data/`, `config.yaml.bak`, and venvs from leaking into git or Docker build contexts).
- Dropped unused `orjson` dependency and duplicate `httpx` in `[dev]`; bumped version to `0.2.0` in `pyproject.toml` and `backend/app.py`.
- Updated `scripts/check_requirements.py` to check `prometheus_fastapi_instrumentator`, `onnxruntime-directml`, runtime env overrides, and `face_embeddings_db_path` writability.
- Deduplicated server bootstrap between `run.py` and `backend/app.py:run_cli()`.

### Backend P0 + P1 Fixes
- Fixed Docker loopback remap logic (`backend/config.py`) so `HYDRUS_API_URL` and `WD_TAGGER_GPU_BACKEND` no longer interfere; kept raw persisted config separate from env overrides so saves don't bake env vars into `config.yaml`.
- Validated `hydrus_web_url` has a non-empty host (`netloc`).
- Fixed `use_gpu=False` being ignored when `gpu_backend` is explicit (`backend/tagger/ort_providers.py`).
- Fixed `ruff` `F821` / closure cancellation race in `backend/services/tagging_service.py` using `functools.partial`.
- Added `force=True` re-download for corrupted WD model caches (`backend/services/model_manager.py`).
- Fixed `clean_orphans` data-loss bug on failed Hydrus metadata batches (`backend/face/service.py`).
- Fixed `_resolve_service_key` crash with real `HydrusClient.get_services()` `list[dict]` responses (`backend/routes/face.py`).
- Improved WS cancellation during `ensure_model`/`tag_files` (final flush + `stopped` event) and Hydrus outage waits; added malformed-JSON guards and moved face session registration inside `_face_detect_lock`.
- Re-raised Hydrus transport errors during image fetch so outage recovery triggers properly; throttled end-of-call `gc.collect()` in `tag_files`; offloaded blocking model-verify/list and face DB reads to `asyncio.to_thread`.
- Fixed `connection.py` pool leak/eviction on failed credential probe, pool invalidation on credential change, and read-only config warning.

### Frontend P0 + P1 Fixes
- Fixed results-screen tag chip removals (`×`) being ignored on Apply (`tagger.js`).
- Fixed supervised auto-tune marking the controller tab as read-only observer (`tagger.js`).
- Fixed Viewer `Predict` ignoring selected model/service, `Backspace` skipping pending-change sync, `Reset` clearing tags instead of reverting edits, and close-timer race on rapid reopen (`viewer.js`, `api.js`).
- Added `ws.onclose` + `settled` guard on tagging WebSocket (`api.js`).
- Fixed Face UI search-button sync, `face_target_tag_service` selection timing, broken Stop button during HTTP `Recognize`, and unhandled promise rejections (`face.js`, `connection.js`, `gallery.js`).
- Fixed Settings Save overwriting `shutdown_tagging_grace_seconds` with `0`, readable Pydantic error alerts, hidden `apply_every` validation, and dark-theme CSS for `number`/`url` inputs and toast background (`settings.js`, `style.css`).
- Converted `#btn-viewer-hydrus-web` to an `<a>` link and hardened `hydrus_web.js` scheme + `/pages` dedupe.
