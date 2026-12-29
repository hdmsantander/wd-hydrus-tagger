# Docker

`wd-hydrus-tagger` ships a **tagger-only** Docker setup. As of **`v0.2.0`**, `hydrus-web` runs as its own independent Linux service outside this repository (see **[UPGRADE_V0_2.md](UPGRADE_V0_2.md)** and `/home/fabian/Documentos/Software/Hydrus web/`).

## Files

- [`Dockerfile`](../Dockerfile) — Python 3.11-slim image; installs `requirements.txt` and `.[face]` extras (no `[dev]`). Runs as non-root **`tagger` (UID/GID 1000)**. **HEALTHCHECK** probes **`GET http://127.0.0.1:8199/api/app/status`** via stdlib `urllib`.
- [`docker-compose.yml`](../docker-compose.yml) — single service **`wd-tagger`** (port **8199**, bind-mounts **`./config.yaml`** and **`./config.example.yaml`** read-only, **`./models`**, **`./logs`**, **`./ort_traces`**, **`./face_data`**), **`restart: unless-stopped`**, **`extra_hosts`** for **`host.docker.internal`**.
- [`docker-compose.amd.yml`](../docker-compose.amd.yml) — AMD overlay: **`GPU_BACKEND=rocm`**, `/dev/kfd` + `/dev/dri`, **`onnxruntime-migraphx`** wheel.
- [`.dockerignore`](../.dockerignore) — excludes `.venv`, `hydrustagger/`, tests, mounted dirs (`models/`, `logs/`, `ort_traces/`, `face_data/`, `face_embeddings.db`), and `config.yaml` / `config.yaml.bak` so secrets and private data are never copied into image layers.

## Starting & Stopping

```bash
./start.sh docker-run -d      # build/start wd-tagger (preflight check runs first)
./start.sh docker-down        # stop and remove container
```

Or directly with Docker Compose:

```bash
docker compose up -d --build
docker compose down
```

Extra compose flags are forwarded (e.g. `--build`, `--force-recreate`). Use `--skip-req-check` to skip the host preflight check.

## Automated Smoke Check (Host)

```bash
./scripts/docker_smoke.sh
```

Exits non-zero if `wd-tagger` `/api/app/status` does not return HTTP 200.

## Tagger UI Link to Standalone `hydrus-web`

When your independent `hydrus-web` Linux service is running (default **`http://127.0.0.1:8080`**), configure:

- **`hydrus_web_url: 'http://127.0.0.1:8080'`** in **`config.yaml`** (or **Settings → Hydrus web URL**), **or**
- **`HYDRUS_WEB_URL=http://127.0.0.1:8080`** in the **`wd-tagger`** container environment (no need to edit read-only `config.yaml`).

The gallery toolbar and full-screen image viewer then show the **Hydrus web** link opening `/pages` in a new tab.

## Read-Only Config in Docker

Compose bind-mounts **`./config.yaml:/app/config.yaml:ro`**. **`PATCH /api/config`** and connection-test credential saves still update **in-memory** config for the running process; when the file is read-only the API returns **`persisted: false`** and a short **`warning`**. Runtime env overrides (`HYDRUS_API_URL`, `HYDRUS_WEB_URL`, `WD_TAGGER_USE_GPU`, `WD_TAGGER_GPU_BACKEND`) are not baked into `config.yaml` when saving.

## Prerequisites on the Host

1. **`config.yaml`** must exist next to `docker-compose.yml` before `docker compose up`. Copy from `config.example.yaml` and set Hydrus URL/key.
2. Keep **`models_dir: './models'`** and **`face_embeddings_db_path: './face_data/face_embeddings.db'`**.
3. Ensure bind-mounted directories are writable by UID/GID 1000:

   ```bash
   mkdir -p models models/face face_data logs ort_traces
   sudo chown -R 1000:1000 models face_data logs ort_traces
   ```

4. Optional GPU:
   - **NVIDIA:** build with **`GPU_BACKEND=cuda`**, set **`WD_TAGGER_USE_GPU=true`** / **`WD_TAGGER_GPU_BACKEND=cuda`**, and uncomment `deploy.resources` in `docker-compose.yml`.
   - **AMD ROCm (Linux):** `./start.sh docker-run` auto-includes `docker-compose.amd.yml` when `/dev/kfd` exists (set `WD_TAGGER_DOCKER_AMD=0` to skip). Note: do not bind-mount Arch/Manjaro `/opt/rocm` into the Debian slim image (glibc mismatch). On Manjaro/Arch hosts, run the tagger **natively** for real GPU acceleration (see [FACE_TAGGING.md](FACE_TAGGING.md)).

## Reaching Hydrus on the Host

Keep **`hydrus_api_url: http://localhost:45869`** in `config.yaml` for native runs. In Docker:

- Compose sets **`HYDRUS_API_URL=http://host.docker.internal:45869`** and **`extra_hosts: host.docker.internal:host-gateway`**.
- The tagger also remaps loopback URLs to `host.docker.internal` automatically when `/.dockerenv` is present and `HYDRUS_API_URL` is unset.

Verify from the host and container:

```bash
curl -sf http://127.0.0.1:8199/api/config | jq -r '.config.hydrus_api_url'
docker compose ps
```

## Validate Configuration (No Build)

```bash
docker compose -f docker-compose.yml config
```
