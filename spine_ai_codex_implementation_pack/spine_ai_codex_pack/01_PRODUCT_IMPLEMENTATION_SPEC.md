# Spine Triage AI — Product Implementation Specification

## 1. Product statement

Build a sovereign, on-premise/Australia-cloud medical-imaging appliance for **2D spine radiographs**. It receives DICOM radiographs, locally learns a site-specific normal reference distribution, assigns an anomaly/priority score to new studies, and returns the result to the client's workflow.

The system must remain useful when the client has only a small number of labelled images. The primary adaptation mechanism is normal-reference learning, not large-scale supervised fine-tuning.

### In scope

- CR/DX 2D spine radiographs.
- Cervical, thoracic, lumbar spine.
- AP/PA and lateral views where metadata/visual routing is adequate.
- DICOM upload/import and DICOM C-STORE receiver.
- Dataset curation by the client's radiology team.
- Locally built anomaly model/reference bank.
- Threshold calibration.
- Held-out validation.
- Study prioritisation.
- Local REST API and DICOM Structured Report-compatible export adapter.
- Auditability and reproducibility.
- CPU functional fallback; NVIDIA GPU acceleration.

### Explicitly out of scope for v1

- CT, MRI, CBCT, fluoroscopy, ultrasound.
- Dental/jaw imaging.
- Disease classification.
- Lesion naming.
- Autonomous diagnosis.
- Automatically removing a study from the radiologist's reading queue.
- Cloud service operated by the vendor.
- Vendor remote access to client images.
- Federated learning between customers.
- LLM/VLM-based clinical interpretation.

## 2. Terminology

Use these terms consistently in code and UI:

- **Reference image**: a radiologist-confirmed normal-appearing image selected to represent the site's expected appearance for a route.
- **Route**: anatomy/view bucket such as `CERVICAL_LATERAL` or `LUMBAR_AP`.
- **Reference bank**: stored frozen feature vectors derived from reference images.
- **Anomaly score**: machine score indicating deviation from the reference distribution.
- **Priority score**: calibrated 0–100 score shown to users.
- **Validation set**: held-out locally labelled data never used to construct the reference bank or calibrator.
- **Model bundle**: immutable versioned collection of backbone metadata, route banks, calibration parameters, thresholds, metrics, and hashes.
- **Research mode**: insufficient evidence for a clinically locked deployment.
- **Locked mode**: a client-authorised model version that has passed configured validation gates.

## 3. Architecture

### 3.1 Services

Implement a monorepo with these runtime services:

1. `web`
   - React + TypeScript + Vite.
   - Browser UI.
   - Never directly reads DICOM files from storage.

2. `api`
   - Python 3.12.
   - FastAPI.
   - SQLAlchemy 2.x + Alembic.
   - Authentication, RBAC, datasets, model registry, training jobs, validation, inference, audit APIs.

3. `worker`
   - Python process using the same package as the API.
   - Claims jobs from PostgreSQL using `SELECT ... FOR UPDATE SKIP LOCKED`.
   - No Redis/Celery dependency.
   - GPU if available; CPU fallback for functional tests.

4. `dicom-scp`
   - `pynetdicom` C-ECHO + C-STORE SCP.
   - Accept only configured radiography SOP classes.
   - Stores inbound DICOM in a quarantine folder and registers ingestion job.

5. `postgres`
   - PostgreSQL 16+.

6. `gateway`
   - Caddy or nginx.
   - TLS termination with client-provided certificate.
   - Exposes browser/API only.

### 3.2 Network topology

Use two Docker networks:

- `ingress`: gateway and DICOM SCP can bind host ports.
- `sovereign_internal`: `internal: true`; API, worker, DB and internal service interfaces.

The worker and database must not have general Internet egress in the production compose file.

Do not call Hugging Face, PyTorch Hub, GitHub, Sentry, PostHog, Google Analytics, npm CDNs, font CDNs, or any other network service at runtime.

All model weights and web assets must be packaged into the release.

### 3.3 Repository layout

Implement approximately:

```text
/
├─ README.md
├─ SECURITY.md
├─ LICENSES/
├─ NOTICE.md
├─ pyproject.toml
├─ uv.lock
├─ docker-compose.yml
├─ docker-compose.dev.yml
├─ .env.example
├─ Makefile
├─ backend/
│  ├─ spine_ai/
│  │  ├─ api/
│  │  ├─ auth/
│  │  ├─ audit/
│  │  ├─ db/
│  │  ├─ dicom/
│  │  ├─ datasets/
│  │  ├─ jobs/
│  │  ├─ ml/
│  │  │  ├─ backbones/
│  │  │  ├─ preprocessing/
│  │  │  ├─ routing/
│  │  │  ├─ anomaly/
│  │  │  ├─ calibration/
│  │  │  ├─ validation/
│  │  │  └─ registry/
│  │  ├─ storage/
│  │  ├─ settings/
│  │  └─ main.py
│  └─ tests/
├─ frontend/
│  ├─ src/
│  ├─ tests/
│  └─ package.json
├─ scripts/
│  ├─ create_synthetic_dicoms.py
│  ├─ import_folder.py
│  ├─ package_offline_release.sh
│  ├─ verify_release.sh
│  ├─ register_model_weights.py
│  └─ datasets/
│     ├─ prepare_csxa.py
│     └─ prepare_fraiwan.py
├─ model_assets/
│  ├─ README.md
│  └─ manifest.example.json
├─ fixtures/
│  └─ synthetic/
└─ docs/
   ├─ INSTALL_OFFLINE.md
   ├─ DICOM_CONFORMANCE.md
   ├─ DATA_FLOW.md
   ├─ MODEL_GOVERNANCE.md
   ├─ VALIDATION_GUIDE.md
   └─ THREAT_MODEL.md
```

## 4. Licensing guardrails

### Allowed default backbone

Default: standard Meta DINOv2 ViT-S/14 or ViT-B/14 weights released under Apache-2.0.

Do **not** use Meta XRay-DINO weights: those are under a non-commercial research licence.

Do **not** use Microsoft RAD-DINO as the default production dependency. Even though its current file licence is MIT, its model card states research use/not intended for clinical practice. Keep the backbone abstraction capable of loading it for separately authorised research, but production configuration must reject it unless a local administrator has explicitly added an approved weight manifest.

### Public data

The repository must not redistribute patient-image datasets.

Provide import/preparation scripts for user-supplied copies and keep a dataset provenance record with:

- dataset name
- version/DOI
- source URL
- local path
- licence identifier
- licence text hash
- allowed purposes
- imported file count
- dataset SHA-256 manifest

Commercial product seed training may use only data that the product owner has cleared for that purpose. `CSXA` and the Fraiwan vertebra dataset are known CC BY 4.0 candidates, but the application must still retain their attribution and provenance.

Do not place VinDr-SpineXR-derived weights in the distributed product unless separate permission has been obtained.

## 5. Data isolation and privacy architecture

### 5.1 Original DICOM

Original inbound DICOM remains in a configurable local client path/volume.

The application database must not store:

- PatientName
- PatientID
- PatientBirthDate
- PatientAddress
- ReferringPhysicianName
- free-text clinical notes

Store only operational metadata required for routing/traceability.

### 5.2 Pseudonymous identifiers

Create local pseudonymous IDs using:

```text
pseudo_study_id = HMAC-SHA256(client_secret, StudyInstanceUID)
pseudo_series_id = HMAC-SHA256(client_secret, SeriesInstanceUID)
pseudo_instance_id = HMAC-SHA256(client_secret, SOPInstanceUID)
```

The HMAC secret is generated locally during installation and never exported.

Never use raw UIDs as filenames in the derived training cache.

### 5.3 Derived training cache

After DICOM preprocessing, write only:

- 16-bit or float normalized image tensors/PNG where needed
- route
- pseudonymous ID
- processing version
- image hash
- optional client label (`REFERENCE_NORMAL`, `ABNORMAL_REVIEW`, `UNSURE`, `EXCLUDE`)

No DICOM headers are copied to the ML cache.

### 5.4 Logs

Implement structured JSON logging with a PHI redaction filter.

A test must fail if keys such as `PatientName` or `PatientID` are emitted.

## 6. DICOM ingestion

### 6.1 Supported inputs

Accept DICOM modality values:

- `DX`
- `CR`

Reject other modalities by default.

Support:

- single-frame monochrome radiographs
- `MONOCHROME1`
- `MONOCHROME2`
- common uncompressed transfer syntaxes
- JPEG/JPEG-LS/JPEG2000 when installed decoding plugin supports it

### 6.2 Networking

Using `pynetdicom`, implement:

- C-ECHO SCP
- C-STORE SCP
- configurable AE title, bind port, allowed calling AE titles and source CIDRs
- storage commitment is out of scope v1

Provide a DICOM conformance statement.

### 6.3 Import modes

Implement three import paths:

1. DICOM C-STORE.
2. Admin folder import CLI.
3. Browser upload limited to research/dev mode and configurable maximum size.

## 7. Routing

The anomaly model must never compare incompatible views.

Canonical routes:

```text
CERVICAL_AP
CERVICAL_LATERAL
THORACIC_AP
THORACIC_LATERAL
LUMBAR_AP
LUMBAR_LATERAL
SPINE_OTHER
UNSUPPORTED
```

Routing precedence:

1. DICOM metadata (`BodyPartExamined`, `ViewPosition`, `SeriesDescription`, protocol fields).
2. Configurable regex routing rules.
3. Lightweight visual route classifier if available.
4. Human correction in dataset UI.

If routing confidence is below threshold, mark `UNSUPPORTED_QC` and do not run it against an unrelated reference bank.

For v1, a deterministic metadata/rule router is mandatory. A visual route classifier is optional but implement its interface.

## 8. Preprocessing

Implement one canonical preprocessing function versioned as `spine_preprocess_v1`.

### 8.1 Pixel processing

Use `pydicom`/`highdicom` concepts correctly:

1. Decode `pixel_array`.
2. Apply modality LUT/rescale if relevant.
3. Apply VOI LUT/window if present and valid; otherwise use robust percentile clipping.
4. Invert `MONOCHROME1` so bone/background orientation is consistent.
5. Convert to float32 in [0, 1].
6. Clip to [0.005, 0.995] percentiles per image when no validated window exists.
7. Preserve aspect ratio.
8. Pad to square with the median border intensity.
9. Resize to 518 × 518 for DINOv2 route.
10. Repeat grayscale channel to 3 channels only at backbone input.

Do not horizontally flip images.

### 8.2 Border/annotation suppression

Burned-in markers, collimation and text can dominate nearest-neighbour anomaly scores.

Implement a conservative foreground mask:

- always ignore outer 3% border
- identify near-uniform dark border components
- remove small disconnected bright components limited to peripheral regions
- never use OCR
- never remove central anatomical pixels based on this heuristic

Store the mask version in the model manifest.

### 8.3 Quality features

Calculate inexpensive QC features:

- width/height
- saturation fraction
- black border fraction
- blur estimate via Laplacian variance
- foreground fraction
- aspect ratio

Use QC only to detect severe unsupported inputs. Do not label disease from QC.

## 9. Database domain model

Implement these tables (names may vary but semantics must remain):

### Users

- id UUID
- username
- password_hash nullable when OIDC-only
- role enum: `ADMIN`, `RADIOLOGIST`, `ML_OPERATOR`, `AUDITOR`
- active
- created_at

### Studies

- id UUID
- pseudo_study_id unique
- received_at
- source_ae nullable
- status
- aggregate_priority_score nullable
- aggregate_decision nullable
- active_model_version nullable

### Images

- id UUID
- study_id
- pseudo_instance_id unique
- local_original_path encrypted/path-tokenised representation
- derived_cache_path nullable
- modality
- route
- routing_confidence
- qc_status
- pixel_hash
- preprocess_version
- created_at

### ImageLabels

- id
- image_id
- label enum: `REFERENCE_NORMAL`, `ABNORMAL_REVIEW`, `UNSURE`, `EXCLUDE`
- user_id
- created_at
- supersedes_label_id nullable

Never allow a label edit to destroy history; create a superseding record.

### Datasets

- id UUID
- name
- purpose enum: `REFERENCE_TRAIN`, `CALIBRATION`, `VALIDATION`, `PUBLIC_BOOTSTRAP`
- frozen boolean
- created_at
- frozen_at
- manifest_hash

### DatasetMembers

- dataset_id
- image_id
- route
- split

Enforce that a validation image cannot simultaneously belong to a reference/calibration dataset for the same model build.

### Jobs

- id UUID
- type enum
- status enum
- parameters JSONB
- progress JSONB
- result JSONB
- locked_by
- locked_at
- created_by
- created_at
- started_at
- finished_at
- error_code nullable
- safe_error_message nullable

### ModelVersions

- id UUID
- semantic_version string
- status enum: `DRAFT`, `VALIDATED_RESEARCH`, `LOCKED`, `RETIRED`
- model_bundle_path
- model_bundle_sha256
- backbone_id
- backbone_sha256
- preprocess_version
- reference_dataset_hash
- calibration_dataset_hash nullable
- validation_dataset_hash nullable
- config JSONB
- metrics JSONB
- thresholds JSONB
- created_by
- approved_by nullable
- created_at
- locked_at nullable

### InferenceResults

- id UUID
- image_id
- model_version_id
- route
- patch_score
- global_score
- calibrated_probability nullable
- priority_score
- decision enum: `PRIORITY_REVIEW`, `STANDARD_REVIEW`, `UNSUPPORTED_QC`
- explanation JSONB containing non-diagnostic machine rationale
- created_at

### AuditEvents

- sequence BIGSERIAL
- occurred_at
- actor_user_id nullable
- event_type
- entity_type
- entity_id
- payload JSONB PHI-free
- previous_hash
- event_hash

Event hash is SHA-256 over canonical JSON plus previous hash, forming a tamper-evident chain.

## 10. Authentication and RBAC

### Required

- Local username/password bootstrap.
- Argon2id password hashing.
- Secure HTTP-only SameSite cookies.
- CSRF protection on browser mutations.
- login rate limiting.
- role checks in API and UI.

### Optional enterprise mode

Support generic OIDC configuration by issuer URL/client ID/claim mappings, but the product must remain fully usable with local auth.

### Role abilities

`ADMIN`
- configure system
- manage users
- approve/lock models
- configure DICOM ingress

`RADIOLOGIST`
- review and label images
- approve validation labels
- inspect results

`ML_OPERATOR`
- curate datasets
- start model builds
- run validation
- cannot lock a clinical model alone

`AUDITOR`
- read-only access to manifests, metrics, audit trail

## 11. Dataset UI

Pages:

### Dataset library

Show counts by:

- route
- label
- site/source if available in non-PHI metadata
- train/calibration/validation split

### Reference curation

Allow radiologist to mark images:

- reference-normal
- abnormal-review
- unsure
- exclude

Require explicit confirmation before freezing a dataset.

Once frozen, membership cannot change. Clone to make a new version.

### Small-data guidance

Show route readiness levels:

- `<16 normal`: insufficient to build reference bank
- `16–63`: experimental/minimal
- `64–199`: preferred pilot range
- `>=200`: stronger local reference coverage

These are engineering readiness levels, not clinical safety guarantees.

## 12. Training/model-build workflow

The UI button may say `Build local model`, but internally the default process is reference-bank construction, not gradient-heavy fine-tuning.

Workflow:

1. Select frozen reference dataset.
2. Validate no split leakage.
3. Preprocess images.
4. Extract frozen DINOv2 patch/global features.
5. Create route-specific reference banks.
6. Build FAISS CPU index or a pure PyTorch/scikit-learn fallback.
7. Compute normal-score distribution.
8. If calibration dataset is supplied, fit calibrator/threshold.
9. If no abnormal calibration data exists, create research threshold based on high quantile of reference-normal leave-one-out scores and mark model `DRAFT/RESEARCH`.
10. Produce immutable model bundle.
11. Validate on held-out set.
12. Only an authorised user can lock deployment.

Model construction must be deterministic when given the same seed/config/data.

## 13. Model bundle format

Each model version is a directory/tar archive:

```text
model_bundle/
├─ manifest.json
├─ NOTICE.txt
├─ backbone/
│  └─ dinov2_vits14.pth   # may be referenced from shared approved asset store
├─ routes/
│  ├─ CERVICAL_AP/
│  │  ├─ memory_bank.npy or .pt
│  │  ├─ faiss.index optional
│  │  ├─ normal_score_stats.json
│  │  └─ calibration.json
│  └─ ...
├─ thresholds.json
├─ validation_metrics.json
└─ sha256sums.txt
```

`manifest.json` must include:

- product version
- model semantic version
- created timestamp
- creator
- backbone name and exact SHA-256
- backbone licence identifier
- code git commit if available
- preprocessing version
- routing version
- route configurations
- dataset manifest hashes
- random seed
- feature layer choices
- coreset ratio
- score aggregation parameters
- calibration algorithm
- thresholds
- validation metrics
- intended-use string
- restrictions

Once locked, no file in a model bundle may be changed. Any change creates a new model version.

## 14. Inference workflow

For each inbound study:

1. Validate modality.
2. Route each image.
3. Preprocess.
4. QC/OOD gate.
5. Load active locked model route.
6. Extract DINO features.
7. Calculate patch anomaly score.
8. Calculate global/OOD score.
9. Calibrate to priority score if calibrator available.
10. Apply route threshold.
11. Save image result.
12. Aggregate study result.

### Study aggregation

Use the maximum priority score among supported images.

If any image is `UNSUPPORTED_QC` and cannot be safely scored, the study cannot receive a reassuring/standard result solely because other views score low. Mark at least `PRIORITY_REVIEW` or a configurable `UNSUPPORTED_QC` study state.

### Output

Return:

```json
{
  "study_id": "pseudonymous-id",
  "model_version": "1.0.0",
  "priority_score": 87.2,
  "decision": "PRIORITY_REVIEW",
  "image_results": [
    {
      "route": "LUMBAR_LATERAL",
      "anomaly_score": 2.18,
      "priority_score": 87.2,
      "decision": "PRIORITY_REVIEW"
    }
  ]
}
```

Never return a diagnosis.

## 15. PACS/RIS integration

### Mandatory

- REST result API.
- Webhook adapter to a **client-controlled local endpoint**.
- DICOM C-STORE ingress.

### Implementable v1 adapter

Using `highdicom`, provide an adapter that can generate a DICOM SR or other standards-compliant derived object containing:

- model version
- numeric priority/anomaly score
- `PRIORITY_REVIEW`/`STANDARD_REVIEW` state
- processing timestamp

Do not encode a disease finding.

Whether the target PACS displays/uses it is vendor dependent; document this clearly.

## 16. REST API

Prefix `/api/v1`.

Required endpoint families:

### Auth

- `POST /auth/login`
- `POST /auth/logout`
- `GET /auth/me`

### System

- `GET /health/live`
- `GET /health/ready`
- `GET /system/status`

### Studies/images

- `GET /studies`
- `GET /studies/{id}`
- `GET /images/{id}/preview` (rendered derived image only, access controlled)
- `POST /images/{id}/labels`

### Datasets

- CRUD/freeze/clone/list members.
- Enforce immutable frozen datasets.

### Jobs

- create model build
- create validation
- list/detail/cancel if safe

### Models

- list/detail
- validation report
- lock
- activate
- retire
- export model bundle

### Inference

- `POST /inference/file` research/admin only
- `POST /inference/study/{id}`
- result lookup

### Audit

- list/filter
- verify chain

Generate OpenAPI documentation locally.

## 17. Frontend UX

Use a restrained healthcare operations UI. No decorative AI marketing language.

Navigation:

- Dashboard
- Inbox/Studies
- Datasets
- Build Model
- Validation
- Models
- Audit
- Settings

### Dashboard

Display:

- studies received today
- priority review count
- standard review count
- unsupported/QC count
- active model version
- route coverage
- last validation date

### Studies

Sortable table:

- received time
- route(s)
- priority score
- decision
- model version
- QC flag

Do not show an AI-generated diagnosis.

### Build Model wizard

1. choose reference dataset
2. data readiness summary
3. model config (advanced options collapsed)
4. build
5. inspect leave-one-out score distribution
6. optionally choose calibration dataset
7. validate

### Validation page

Display:

- sensitivity/recall for abnormal-review cases
- specificity for reference/normal cases
- ROC-AUC when both classes exist
- PR-AUC
- false-negative count
- false-positive count
- confusion matrix
- bootstrap confidence intervals
- performance by route

Warn loudly when sample size is small.

## 18. Audit and governance

Audit at minimum:

- login/logout failures/successes
- label creation/supersession
- dataset freeze/clone
- model build start/finish/failure
- validation execution
- model lock/activation/retirement
- configuration changes
- DICOM source configuration changes
- exports

Never audit PHI.

Add `Verify audit chain` function that recomputes the hash chain.

## 19. Configuration

Use environment variables + DB-backed admin configuration.

Important settings:

- DICOM AE title
- allowed calling AE titles/CIDRs
- DICOM bind port
- data root
- derived cache root
- model root
- active model
- maximum upload size
- GPU device
- OIDC settings
- TLS cert paths
- session TTL
- local webhook allowlist

Do not allow webhook destinations outside configured private/local ranges unless an admin explicitly enables it with a warning.

## 20. Job system

Implement DB-backed worker queue.

Claiming pseudocode:

```sql
BEGIN;
SELECT id
FROM jobs
WHERE status = 'QUEUED'
ORDER BY created_at
FOR UPDATE SKIP LOCKED
LIMIT 1;
UPDATE jobs SET status='RUNNING', locked_by=:worker, locked_at=now() WHERE id=:id;
COMMIT;
```

Heartbeat long-running jobs.

If worker dies, jobs whose heartbeat is stale can be marked `INTERRUPTED` and retried by an admin.

## 21. Offline release

Provide:

- `scripts/package_offline_release.sh`
- `scripts/verify_release.sh`

Release archive contains:

- Docker images saved as tar archives or OCI layout
- frontend assets
- Python wheels/npm build already embedded in image
- approved DINOv2 weight file
- SHA-256 manifest
- NOTICE/licence files
- compose file
- installation docs

Installation must not perform an Internet pull.

## 22. Security baseline

Implement:

- no telemetry
- no third-party JS/CDN
- TLS termination
- Argon2id
- CSRF
- secure cookies
- RBAC
- input size limits
- DICOM parser exception handling
- path traversal protection
- no user-controlled shell execution
- dependency lockfiles
- health endpoints without secrets
- secrets only via env/file mounts
- no raw stack trace returned to browser
- API request IDs
- PHI log redaction
- audit hash chain

Document a threat model including:

- malicious/invalid DICOM
- compromised workstation
- insider label change
- model/data poisoning
- dependency compromise
- accidental outbound connection
- stolen model bundle

## 23. Engineering quality

Python:

- `ruff`
- `mypy`
- `pytest`
- type hints on public functions
- Pydantic v2 request/response schemas

Frontend:

- ESLint
- TypeScript strict
- Vitest
- Playwright smoke tests

Database:

- Alembic migrations
- transaction boundaries
- uniqueness constraints

All runtime errors shown to users must be safe and actionable without leaking PHI or filesystem secrets.

## 24. Default dependency choices

Prefer:

- FastAPI
- SQLAlchemy
- Alembic
- psycopg
- pydantic-settings
- pydicom
- pynetdicom
- highdicom
- PyTorch
- torchvision
- scikit-learn
- numpy/scipy
- FAISS CPU where available, with pure sklearn/torch fallback
- Pillow
- OpenCV only if actually needed for masks/QC
- React/TypeScript/Vite

Do not add Kubernetes, Kafka, Redis, Airflow, Spark or a service mesh to v1.

## 25. Definition of implementation completeness

The repository is not complete unless:

- a synthetic DICOM can be C-STORE'd into the local SCP
- it appears in the UI
- a user can label synthetic images as reference-normal
- a reference dataset can be frozen
- a model/reference bank can be built on CPU
- a model can be validated on synthetic test images
- a model can be locked/activated in research/test environment
- a new synthetic image can be inferred
- result appears in UI/API
- audit chain records the operations
- Docker Compose brings up the entire stack
- all mandatory tests in `03_ACCEPTANCE_AND_TEST_PLAN.md` pass
