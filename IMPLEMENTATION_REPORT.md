# Implementation report

## Implemented

- FastAPI, SQLAlchemy and Alembic backend with PostgreSQL production deployment, an explicit one-shot migration service, persistent configuration, and isolated SQLite functional tests.
- Local Argon2id authentication, secure HTTP-only SameSite cookies, CSRF protection, login rate limiting, API/UI role checks, PHI-redacted JSON logs, HMAC pseudonyms, and a tamper-evident audit chain.
- DX/CR research import and DICOM C-ECHO/C-STORE SCP with calling-AE/source-network controls, modality rejection, quarantine-first ingestion, path-tokenised originals, header-free derived images, and no patient identifiers in URLs or API payloads.
- Canonical route/QC handling, MONOCHROME1/2 and VOI-aware preprocessing, aspect-preserving padding, conservative masking, metadata routing, and the disabled-by-default visual-router interface.
- Governed labels and datasets with supersession history, purpose separation, study-level leakage prevention, readiness bands, freeze/clone behavior, and embedding-diversity candidate selection.
- Offline standard DINOv2 ViT-S/14 loader with manifest/hash verification and no runtime download. Route-specific normal-reference banks use bounded patch sampling, nearest-neighbour patch scoring, Ledoit-Wolf Mahalanobis global/OOD scoring with safe fallback, leave-one-out normal statistics, and optional logistic calibration. A gated frozen-feature linear head is available only when explicitly enabled with sufficient labels.
- Fail-safe inference that emits only `PRIORITY_REVIEW`, `STANDARD_REVIEW`, or `UNSUPPORTED_QC`; missing routes, QC failures, model/hash errors and inference errors never produce a reassuring result or named diagnosis.
- PostgreSQL jobs claimed with `FOR UPDATE SKIP LOCKED`, worker heartbeat/progress, interrupted-job recovery, reference build, held-out validation, model bundle hashing, research/clinical gates, locking, activation, retirement and export.
- Functional React/Vite operations UI for Dashboard, Studies, Datasets, Build Model, Validation, Models, Audit and Settings, including real API mutations and role-aware controls.
- Offline Docker deployment with internal-only data network, PostgreSQL password file resolution, HTTPS gateway, API/worker/DICOM/web images, exact runtime requirements export, approved-model manifest, release checksums and synthetic-only DICOM fixtures.
- Documentation for startup, offline installation, data flow, DICOM conformance, model governance, local validation and security boundaries.

## Verification completed on 2026-08-20

- `uv run ruff check backend scripts`: passed.
- `uv run mypy backend/spine_ai`: passed, 43 source files checked.
- `uv run pytest -q`: 24 passed in 64.33 seconds; one upstream Starlette/httpx deprecation warning.
- `uv run pytest -q -m integration`: 4 passed, 20 deselected in 36.21 seconds; one upstream warning.
- `npm run lint`: passed.
- `npm run build`: passed; production bundle generated.
- `npm test -- --run`: 1 passed.
- `npm run test:e2e`: 1 passed in 6.2 seconds.
- In-app browser verification: all eight authenticated navigation sections rendered their expected functional controls; audit-chain verification succeeded; no browser console errors were present.
- `docker compose config --quiet` and the merged development Compose configuration: passed.
- `docker compose build`: API and web production images built successfully with CPU-only PyTorch 2.5.1 and torchvision 0.20.1.
- Production Compose smoke: migration reached `0002_system_config (head)`; PostgreSQL, API, worker, DICOM SCP, web and HTTPS gateway started; readiness and authenticated dashboard returned HTTP 200; DICOM C-ECHO returned `0x0000`.

## Optional-only items not implemented

- Generic enterprise OIDC mode.
- A trained visual route classifier; the required interface and safe metadata-rule default are implemented.
- FAISS acceleration; exact sklearn/NumPy nearest-neighbour behavior is implemented.
- Compressed DICOM transfer-syntax codec plugins.
- Scanner fingerprint dashboards and scanner-specific OOD tests.
- Report-derived candidate labels.
- GPU benchmarking and locally executed public-dataset experiments.

## Environment-specific limitation

The release packaging shell scripts could not execute on this Windows host because no Bash runtime is installed. Their inputs and fail-closed model-manifest logic are present, but final archive/checksum execution must run on the documented approved Bash-capable build host.

The approved standard DINOv2 weight is intentionally not redistributed and was not available in `model_assets`, so real-weight DINOv2 numerical inference and offline release packaging were not run. The deterministic tiny encoder was used only for synthetic software acceptance tests and local development.

No clinical accuracy, clinical safety, regulatory approval or deployment readiness is claimed. Synthetic/public-data tests establish software functionality only; the Australian client must perform representative local clinical validation before clinical deployment.
