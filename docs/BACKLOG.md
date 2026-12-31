# Engineering Backlog & Sequenced Roadmap (`v0.2.1` Baseline)

This document formalizes the multi-wave roadmap for **face recognition retagging**, **Hydrus 3-service tag organization & reuse**, **hardware/ONNX acceleration**, **general Web UI improvements**, and **supervised model training using Hydrus ground truth**.

---

## 1. Hydrus Three-Service Tag Architecture

To retag large libraries cleanly without polluting manual metadata or mixing WD14 tags with face-clustering markers, tags are separated across three local Hydrus tag services:

| Hydrus Tag Service | Role | Ownership & Rules |
|---|---|---|
| **`my tags`** | Human-curated structured ground truth (`person:<name>`, `character:<name>`, `series:*`, `creator:*`, custom taxonomy) | **Read-only to AI pipelines.** Never modified or pruned by automated tagging. Placed at the **top** of `tags -> manage where siblings and parents apply` so manual siblings/parents govern display. Used as ground truth for identity seeding (`HT-02`), cross-service deduplication (`HT-03`), threshold calibration (`MT-04`), and supervised ML training (`MT-01`..`MT-03`). |
| **`tagger`** | Automated WD14 v3 tags (`wd14:<model>`, general tags, `character:*`, `rating:*`) | Controlled by `target_tag_service: "tagger"`. Also referenced as a legacy read service (`face_reference_tag_services: ["tagger"]`) so existing pre-migration face markers (`ai face detected`, `face not visible`) and sibling-mapped `person:p#` tags save rescanning time before/during migration to `ai faces`. |
| **`ai faces`** | Dedicated face recognition service | Controlled by `face_target_tag_service: "ai faces"`. Uses **`ai faces`** as the canonical detected-face marker tag (treated as equivalent to legacy `ai face detected`), `face not visible` for 0-face images, seeded canonical `person:<name>` (and unambiguous single-face `character:<name>`) tags, and stable `person:p#` cluster tags for novel recurring people. |

---

## 2. Reference Hardware Profile (`angrybox`)

All throughput defaults and Wave 1B runtime optimizations target the measured host profile:

- **CPU & RAM:** AMD Ryzen 7 5700X3D (`8` physical cores / `16` threads, `96 MB` L3 3D V-Cache), `32 GiB` DDR4 RAM (`cpu_intra_op_threads: 8`, `cpu_inter_op_threads: 1`).
- **GPU & Runtime:** AMD Radeon RX 7800 XT (`Navi 32`, RDNA 3, **`16 GiB` GDDR6 VRAM**), `onnxruntime 1.27.1` with `MIGraphXExecutionProvider` (`use_gpu: true`, `gpu_backend: rocm`).
  - Enable `migraphx_fp16_enable: true` (RDNA 3 FP16 acceleration; allows WD14 EVA02/ViT-Large and InsightFace `buffalo_l` to coexist well under `4 GiB` VRAM at `batch_size: 16`).
  - Store compiled MIGraphX `.mxr` graphs on NVMe (`~/.cache/wd-hydrus-tagger/migraphx`) and zero-pad partial batches to fixed `batch_size` to eliminate multi-minute dynamic-shape recompilation stalls.
- **Split Storage (`NVMe` + `14.6 TB` Rotational HDD):**
  - Workspace, `face_embeddings.db`, and bulk media storage reside on `/dev/sda1` (`14.6 TB` Toshiba 7200 RPM HDD, `ROTA=1`); system caches (`/home/fabian/.cache`) reside on `nvme1n1p1` (`Sabrent Rocket 4.0 Plus` PCIe 4.0 NVMe, `ROTA=0`).
  - Keep `hydrus_download_parallel: 6` (`4–8` range prevents 16-way mechanical HDD head thrashing) paired with **1-batch async lookahead prefetch** during GPU execution, and configure SQLite with `WAL` + `synchronous=NORMAL` + `mmap_size=256MB` + single-transaction bulk commits.
- **Hydrus Transport:** Local loopback (`http://angrybox:45869` → `127.0.1.1`); immutable `/api/files/*` responses use `Cache-Control: private, max-age=86400, immutable` so gallery paging and viewer navigation do not re-hit the HDD.

---

## 3. Formalized Epics & Tickets

### Wave 1A — `ai faces` Service/Marker, Reference Migration, Face DB v2 & Fast Delta Recognize

| ID | Priority | Title | Summary & Acceptance Criteria |
|---|---|---|---|
| **`HT-01`** | `P0` | Hydrus Tag Relationship Client & 3-Service Config | Add `apply_multi_service_tag_actions_batch`, `apply_tag_actions_batch`, `get_siblings_and_parents`, `search_tags`, and `clean_tags` to `HydrusClient`; add `face_target_tag_service="ai faces"`, `face_marker_detected="ai faces"`, `face_marker_detected_aliases=["ai face detected"]`, `face_reference_tag_services=["tagger"]`, and `face_trusted_read_services=["my tags"]`; compute disjoint set-diff `compute_face_service_tag_delta`. |
| **`FT-02`** | `P0` | SQLite WAL/mmap Schema v2, `scanned_files` Cache & Stable Cluster IDs | Non-destructive v2 migration on `face_embeddings.db` (`WAL`, `mmap_size=256MB`), monotonic `person_id` watermark, `scanned_files(file_hash, face_count)` faceless skip table, `purge_invalid_hashes()` (removes legacy 19 `'deadbeef'` rows), single-transaction `assign_faces_bulk`, and **Centroid Hungarian / Overlap Remapping** preserving `>= 95%` of `person:p#` IDs across `Full recluster`. |
| **`HT-02`** | `P0` | Atomic `tagger` → `ai faces` Reference Migration & `my tags` Identity Seeding | `POST /api/face/migrate` (dry-run + atomic multi-service batch apply): converts `ai face detected` → `ai faces` on `ai faces`, backfills `face not visible` into `scanned_files(face_count=0)` + `ai faces` so 0-face images never rescan, harvests sibling-mapped `person:p#` references, and cleans legacy face tags from `tagger`. `identity_seeding.py` seeds outlier-pruned prototypes from `my tags` (`person:*` + unambiguous single-face `character:*`) + Hydrus siblings to tag known people directly. |
| **`FT-01`** | `P0` | Set-Diff Batched `Recognize` Sync & Cancellable Progress | Replace `4 × N` per-stage sequential file POSTs with in-memory staged clustering + single end-of-run set-diff batched Hydrus sync (`0` HTTP calls on unchanged files, no `"0"`/`"1"` tag collisions), `POST /api/face/recognize/cancel` + UI Stop button, and UI service-collision warning + Migrate modal/flow. |

---

### Wave 1B — Hardware/MIGraphX Acceleration, General WD14 Models & General Web View

| ID | Priority | Title | Summary & Acceptance Criteria |
|---|---|---|---|
| **`GM-01`** | `P0` | RX 7800 XT MIGraphX FP16, NVMe Cache & Static-Batch Padding | Pass `migraphx_fp16_enable="1"` and NVMe `migraphx_model_cache_dir` (`~/.cache/wd-hydrus-tagger/migraphx`) to `MIGraphXExecutionProvider`; zero-pad partial batches (`1 <= n < batch_size`) to fixed `batch_size` and slice `probs[:n]` to prevent mid-run/Viewer MIGraphX recompiles; vectorize NumPy label thresholding in `TaggerEngine.predict()`. |
| **`GM-02`** | `P1` | High-MP Photo Preprocessing & Async Lookahead Batch Prefetch | Apply JPEG `im.draft()` + resize-longest-edge-before-square-pad (`180×` lower intermediate buffer on 24 MP photos) across a bounded thread pool; overlap Batch `k+1` Hydrus fetch/decode concurrently with Batch `k` GPU inference. |
| **`GM-03`** | `P1` | Real-Photo Library WD14 Tag Hygiene Controls | Add `wd_enable_character_tags` (with Tagger sidebar toggle to prevent anime character hallucinations on real-people photo batches), `wd_max_general_tags` top-K cap, and `wd_tag_blocklist`. |
| **`WV-01`** | `P1` | Immutable HTTP Media Caching & Idle Next-Page Thumbnail Prefetch | Add `Cache-Control: private, max-age=86400, immutable` on `/api/files/{id}/thumbnail` and `/api/files/{id}`; remove duplicate synchronous `renderGrid()` + redundant `getConfig()` per search; fix `prefetchGalleryThumbnails()` to pre-warm `currentPage + 1`. |
| **`WV-02`** | `P1` | Large-Library Search, Autocomplete, Sort, Page-Jump & Dual Badges | Bind `Enter` on `#input-search-tags`, add `/api/files/autocomplete_tags` (`HydrusClient.search_tags`), expose Sort order, Page size (`50/100/200`), First/Last/Jump-to-page, Quick Filter chips (*Untagged WD*, *Unscanned Face*, *Images Only*), `Select page` vs `Select all search`, and dual `tagger` + `ai faces` badges. |
| **`WV-03`** | `P1` | Viewer Multi-Service Switcher, Non-Blocking Predict & Video Support | Add inline active-service selector (`my tags` / `tagger` / `ai faces`) + tag autocomplete in Viewer, merge `Predict` directly as `Pending add` chips with confidence `%` (no `window.confirm`), support `<video controls>` for `video/*`, and idle-preload adjacent files. |
| **`WV-04`** | `P1` | Compact Terminal Results on Massive `Tag all` Runs | Omit empty `pending == []` rows from terminal `Tag all` WebSocket `complete` payloads when incremental Hydrus writes already flushed tags, bounding Python and browser RAM on 100k+ file jobs. |

---

### Wave 2 — Clustering Precision, Fast Face Detect, Clean WD14 Upgrade & Cluster Browser

| ID | Priority | Title | Summary & Acceptance Criteria |
|---|---|---|---|
| **`FT-03`** | `P1` | Centroid-Constrained Clustering, Face Quality Gating & Diagnostics | Enforce `dist(emb, centroid) <= max_centroid_distance` (`0.42`) to stop transitive chaining; gate cluster core formation by minimum bbox size (`40px`) and pose/landmark quality; update default stages to `[20, 8, 4, 2]`; add `GET /api/face/diagnose` distance histogram preview. |
| **`FT-04`** | `P1` | `allowed_modules` Trimming & Parallel `detect_batch()` Pipeline | Pass `allowed_modules=["detection", "recognition"]` to InsightFace `FaceAnalysis` (dropping 3 unused ONNX models); refactor `detect_batch()` to prefetch/decode concurrently (`hydrus_download_parallel`) and batch SQLite + Hydrus marker writes. |
| **`HT-03`** | `P1` | Hydrus Search Predicate Pushdown, Cross-Service Dedupe & Clean WD Upgrade | Push `-wd14:<model>` / `-ai faces, -ai face detected, -face not visible, system:filetype is image` into `/get_files/search_files`; deduplicate against `my tags` `display_tags` / `get_siblings_and_parents`; add **Clean AI Service Upgrade Mode** (diffs and removes stale lower-tier WD14 predictions on `tagger`, strictly blocked if target service is `my tags`). |
| **`HT-04`** | `P1` | In-App Face Cluster Browser, Crop Endpoint, Viewer Bboxes & Sibling Export | Add `GET /api/face/persons`, `GET /api/face/faces/{id}/crop`, `GET /api/face/files/{hash}/faces`, cluster rename/merge endpoints, bulk Hydrus sibling paste exporter (`person:p# -> person:<name>`), and toggleable face bounding-box overlay in the Viewer. |

---

### Wave 3A — Model Training Step 1: Supervised Face Identity Classifier Using Hydrus

| ID | Priority | Title | Summary & Acceptance Criteria |
|---|---|---|---|
| **`MT-01`** | `P1` | Supervised ArcFace Identity Classifier & Active-Learning Review Queue | Train a calibrated open-set classifier (`LogisticRegression` / `MLPClassifier` + cosine prototype ensemble in `backend/face/classifier.py`) directly on `face_embeddings.db` + `my tags` (`person:*` / `character:*`) in `< 10s`. Auto-tags high-confidence matches on `ai faces`, routes uncertain margin faces to an **Active-Learning Review Queue** (one-click confirm writes to Hydrus and retrains), and routes out-of-distribution unknown faces to novel `person:p#` clustering. |

---

### Wave 3B — Model Training Step 2: Hydrus Dataset Export & Custom Tagger Models

| ID | Priority | Title | Summary & Acceptance Criteria |
|---|---|---|---|
| **`MT-02`** | `P1` | Leak-Free Hydrus Dataset Curation & Training Exporter | `backend/training/dataset_exporter.py` + CLI (`./wd-hydrus-tagger.sh export-dataset`): queries Hydrus services, canonicalizes tags via `get_siblings_and_parents` (`ideal_tag`), strips internal markers (`wd14:*`, `ai faces`, `face not visible`), builds cluster/similarity-grouped `train / val / test` splits to prevent burst-shoot leakage, and exports (a) images/crops + `.txt` caption sidecars (`metadata.jsonl`) and (b) multi-label Parquet/CSV + `selected_tags.csv`. |
| **`MT-04`** | `P2` | Local Custom ONNX Model Registry & Empirical Per-Tag Threshold Calibrator | Auto-discover local custom models in `./models/custom/<slug>/` (`model.onnx` + `selected_tags.csv` + optional `thresholds.json`) with custom markers (`custom:<slug>`); add empirical calibrator computing per-tag $F_{0.5}$-optimal thresholds against curated `my tags` validation sets in Hydrus. |
| **`MT-03`** | `P2` | Custom Multi-Label Vision Tag Probe on Cached Backbone Embeddings | Extract and cache penultimate feature vectors from `wd-eva02-large-tagger-v3` / `wd-swinv2-tagger-v3`, train a class-balanced multi-label MLP/linear probe on custom `my tags` namespaces (non-Danbooru people, niches, creator/photography tags, quality tiers), and export standalone ONNX + `selected_tags.csv` + `thresholds.json` compatible with `TaggerEngine`. |

---

### Wave 4 — Calibration Polish & Video Face Deduplication

| ID | Priority | Title | Summary & Acceptance Criteria |
|---|---|---|---|
| **`TL-01`** | `P2` | `T-Learn` Phase-C Supervised Gate & `learning_phase` Throughput Report | Add supervised approval gate at Phase L → Phase C transition (`reason: "phase_c_commit"`), populate `baseline` vs `tuned_estimate` vs `commit_actual` in `tuning_report`, and add client JSON report download. |
| **`TL-02`** | `P3` | UI Search Bounds Form, Apply `performance_results.yaml` & Reload Rate Limit | Add collapsible `tuning_bounds` UI inputs, one-click apply of `performance_results.yaml` to Settings, and `min_seconds_between_reloads` / `max_ort_reloads_per_session` guards. |
| **`FT-05`** | `P3` | Opt-In Video Frame Face Detection & Per-Video Track Medoid Deduplication | Enable `face_detect_videos: bool = False` using `video_frames.py` with filesize guard and intra-video track clustering so a 30-frame video stores 1–3 medoid embeddings rather than 30 duplicates. |
