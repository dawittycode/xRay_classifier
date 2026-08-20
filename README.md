# Spine Triage AI

Spine Triage AI is a sovereign, offline-first appliance for prioritising 2D spine radiograph review. It emits `PRIORITY_REVIEW`, `STANDARD_REVIEW`, or `UNSUPPORTED_QC` with numerical scores. It does not name medical conditions or remove studies from human review.

Synthetic/public-data tests establish software functionality only. They do not establish clinical accuracy, clinical safety, regulatory approval, or deployment readiness. The Australian client must perform representative local clinical validation before clinical deployment.

## Start the complete development stack

The simplest one-command startup is Docker Compose:

```powershell
make dev
```

Open `https://localhost:8443`. The packaged Caddy configuration uses an offline internal certificate for development; a browser may require local trust/confirmation. Replace it with the client-provided certificate for deployment. Development Compose enables the deterministic tiny functional encoder and research controls. It is not a clinical model.

The development account is `admin` / `admin`. Change it before any shared use.

To run directly on the host, install once:

```powershell
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
python scripts/create_synthetic_dicoms.py
Set-Location frontend
npm ci
Set-Location ..
```

Then run these processes in separate terminals:

```powershell
$env:PYTHONPATH = "backend"
python -m uvicorn spine_ai.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

```powershell
$env:PYTHONPATH = "backend"
python -c "from spine_ai.jobs.worker import worker_loop; worker_loop()"
```

```powershell
$env:PYTHONPATH = "backend"
python -c "from spine_ai.dicom.scp import start_scp; start_scp()"
```

```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Host-development URLs are:

- UI: `http://127.0.0.1:5173`
- API: `http://127.0.0.1:8000`
- OpenAPI: `http://127.0.0.1:8000/docs`
- DICOM SCP: AE title `SPINE_TRIAGE`, port `11112`

## Functional workflows

The authenticated UI provides:

- Dashboard: daily counts, active model, and route coverage.
- Inbox / Studies: DICOM research import, derived previews, route correction, immutable label history, and prioritisation execution.
- Datasets: create, curate, freeze, clone, remove draft members, readiness bands, leakage protection, and local embedding-diversity candidates.
- Build Model: route-specific frozen-feature reference-bank jobs with optional compact calibration.
- Validation: held-out metrics, confidence intervals, confusion matrix, route reports, and small-sample warnings.
- Models: integrity-gated research/clinical lock evaluation, activation, retirement, and bundle export.
- Audit: filtered tamper-evident events and chain verification.
- Settings: approved local configuration changes and account creation, restricted by role.

## Approved production backbone

Production defaults to standard Apache-2.0 DINOv2 ViT-S/14 loaded only from a local, hash-pinned manifest. No runtime download occurs. XRay-DINO, RAD-DINO, VinDr-derived weights, and other restricted/research assets are rejected as the production default.

Place the approved standard weight in `model_assets`, then register it for the container path:

```powershell
python scripts/register_model_weights.py --weights model_assets/dinov2_vits14.pth --runtime-path /model_assets/dinov2_vits14.pth
```

The default model build is route-separated patch nearest-neighbour anomaly scoring plus global OOD scoring and optional lightweight logistic calibration. The deterministic tiny encoder is activated only by `TEST_BACKBONE=tiny` for software tests/development.

The default image build uses pinned CPU PyTorch wheels. For an approved NVIDIA CUDA 12.4 image build, set `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124` before `docker compose build`, then validate the image and GPU driver combination locally before packaging.

## Tests

Run the complete suite:

```powershell
make lint
make typecheck
make test
make test-integration
make test-e2e
```

Equivalent direct commands:

```powershell
python -m ruff check backend scripts
python -m mypy backend/spine_ai
python -m pytest -q
python -m pytest -q -m integration
Set-Location frontend
npm run lint
npm run build
npm test
npm run test:e2e
```

The integration suite uses only generated synthetic DICOMs and includes real local C-ECHO/C-STORE networking, queued ingestion, CPU reference-bank construction, held-out validation, research lock/activation, RBAC/CSRF, privacy, fail-safe inference, and audit-chain checks.

## Offline release

On an approved connected build host, after the approved weight and all base images are present:

```bash
bash scripts/package_offline_release.sh
bash scripts/verify_release.sh dist/offline-release
```

The package script refuses a missing or hash-mismatched model asset, builds and saves the required images, copies installation/licence material, and creates `SHA256SUMS`. Production startup does not pull packages, models, fonts, telemetry, or web assets.

See [offline installation](docs/INSTALL_OFFLINE.md), [data flow](docs/DATA_FLOW.md), [model governance](docs/MODEL_GOVERNANCE.md), [validation guide](docs/VALIDATION_GUIDE.md), [DICOM conformance](docs/DICOM_CONFORMANCE.md), and [threat model](docs/THREAT_MODEL.md).

The detailed component, trust-boundary and ML data-flow diagram is [LOW_LEVEL_ARCHITECTURE.svg](docs/LOW_LEVEL_ARCHITECTURE.svg).

The low-level runtime and data-flow diagram is in [architecture](docs/ARCHITECTURE.md).
