# Spine Triage AI — Codex One-Shot Build Pack

## Purpose

This folder is the complete implementation brief for an autonomous coding agent. The goal is to build a **spine X-ray screening/triage appliance** that is deployed entirely inside an Australian client's infrastructure and can be locally adapted with very little client data.

The product does **not diagnose or name a pathology**. It emits a study-level priority/anomaly score that helps a radiologist decide what to review first. Every study remains subject to human radiologist review.

## Core product constraint

The vendor/developer must never need access to client patient images. The Australian client owns and runs:

- DICOM ingestion
- training/reference data
- GPU compute
- model creation
- validation
- deployment
- inference
- audit records

The application must work without Internet access after installation. No telemetry, analytics, crash upload, model download, or hidden egress is allowed.

## Low-data strategy

The product must **not depend on conventional end-to-end fine-tuning**. The default model path is:

1. Frozen DINOv2 ViT-S/14 feature extractor (Apache-2.0 weights).
2. Separate normal-reference banks per anatomy/view route.
3. Patch-level nearest-neighbour anomaly scoring inspired by AnomalyDINO/PatchCore.
4. Global embedding/OOD score.
5. Optional calibration with a small number of locally labelled abnormal cases.
6. Optional frozen-feature linear classifier only when enough labels exist.

This means the application can technically initialise a route with as few as **16 confirmed-normal images**, although 64–200 normal images per route are preferred. Small data may be enough to build the model, but **clinical validation still requires an adequately representative held-out dataset**. The application must distinguish these concepts and must never imply that 16 images are enough to prove clinical safety.

## What Codex should read

Read every file in this folder before writing code, in this order:

1. `00_READ_FIRST.md`
2. `01_PRODUCT_IMPLEMENTATION_SPEC.md`
3. `02_ML_LOW_DATA_SPEC.md`
4. `03_ACCEPTANCE_AND_TEST_PLAN.md`
5. `04_RESEARCH_SOURCE_REGISTRY.md`
6. `05_PRE_SHIP_TUNING_PLAYBOOK.md`
7. `CODEX_ONE_SHOT_PROMPT.txt`

If requirements conflict, the priority order is:

1. Patient-data isolation and safety invariants
2. Acceptance tests
3. Product implementation spec
4. ML spec
5. Source registry

## Implementation rule

Implement the complete repository. Do not return a plan only. Do not leave TODOs, stubs, `pass`, placeholder UI actions, fake training, mock production endpoints, or unimplemented API methods.

Where the spec says an optional capability may be disabled, implement the interface and a working disabled/default path rather than leaving unfinished code.

## Intended repository outcome

The finished repository should start in development mode with one command and include:

- API service
- browser UI
- PostgreSQL
- GPU/CPU worker
- DICOM C-STORE SCP gateway
- local encrypted-at-rest-compatible filesystem storage abstraction
- model registry
- training/reference-bank jobs
- inference API
- validation/calibration workflow
- audit trail
- Docker Compose deployment
- offline packaging scripts
- unit/integration/end-to-end tests
- synthetic DICOM fixtures only; no real patient images in the repo

## Hard safety invariant

Never display the words `normal`, `disease free`, `no pathology`, `negative`, or a named medical diagnosis as the inference conclusion.

Allowed output concepts are:

- `PRIORITY_REVIEW`
- `STANDARD_REVIEW`
- `UNSUPPORTED_QC` (always treated at least as priority review)
- numerical `priority_score` / `anomaly_score`

This is a prioritisation system, not a diagnostic output system.
