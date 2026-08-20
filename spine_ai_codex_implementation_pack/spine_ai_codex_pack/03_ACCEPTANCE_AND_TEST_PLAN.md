# Spine Triage AI — Acceptance and Test Plan

## 1. Definition of done

Codex must treat every P0 item below as mandatory. The repository is not complete until the P0 suite passes from a clean checkout with documented commands.

## 2. Required commands

Provide a Makefile with working commands:

```text
make bootstrap
make lint
make typecheck
make test
make test-integration
make test-e2e
make synthetic-data
make dev
make down
make build
make package-offline
make verify-release
```

`make bootstrap` may access the Internet in a developer environment to install dependencies, but production/offline installation must not.

## 3. P0 — privacy/data isolation tests

### P0.1 PHI not stored in database

Create a synthetic DICOM containing obvious fake values:

- PatientName = `PHI_TEST^NEVER_STORE`
- PatientID = `PID-SECRET-123`
- PatientBirthDate = `19600101`

Ingest it.

Assert these strings do not appear in:

- PostgreSQL text dump
- application logs
- derived image metadata JSON
- model manifests
- audit payloads

Original synthetic DICOM is allowed to retain them only in the original DICOM storage location.

### P0.2 Pseudonymous IDs

Assert DB identifiers are HMAC-derived and do not equal raw DICOM UIDs.

### P0.3 No telemetry

Static scan repository/build for known telemetry packages and external JS/CDN references.

Production config must not contain Sentry/PostHog/GA/etc.

### P0.4 Outbound network architecture

Production compose must place worker/DB on `internal: true` Docker network.

Document how to test from worker container that a public Internet endpoint is unreachable.

## 4. P0 — DICOM tests

### P0.5 C-ECHO

Start stack and verify a pynetdicom SCU can C-ECHO the gateway.

### P0.6 C-STORE

Send a synthetic DX DICOM by C-STORE.

Assert:

- SCP returns success
- study registered
- image registered
- ingestion job completes
- preview derived

### P0.7 MONOCHROME1

Create equivalent MONOCHROME1 and MONOCHROME2 fixtures and assert canonical processed intensity orientation is equivalent within tolerance.

### P0.8 Unsupported modality

Send synthetic CT/MR DICOM and assert it is rejected or quarantined as unsupported, never scored as spine X-ray.

### P0.9 Corrupt DICOM

Malformed file must not crash service. Safe error recorded without raw binary/PHI output.

## 5. P0 — routing/preprocessing tests

### P0.10 Metadata routing

Fixtures with cervical/lumbar + AP/lateral metadata route to correct canonical route.

### P0.11 Unknown route

Ambiguous fixture routes to `SPINE_OTHER`/`UNSUPPORTED`, not a guessed normal bank.

### P0.12 Aspect preservation

Known synthetic rectangle remains geometrically correct after pad/resize.

### P0.13 Border masking

Peripheral synthetic marker is excluded by conservative peripheral mask while central anatomy-like pixels remain.

## 6. P0 — dataset governance tests

### P0.14 Immutable freeze

Create dataset, add members, freeze it, then assert API refuses membership mutation.

### P0.15 Clone workflow

Clone frozen dataset and modify clone successfully.

### P0.16 Split leakage prevention

Attempt to place images from same pseudonymous study in both reference and validation sets for one model. API must reject.

### P0.17 Label history

Changing a label creates a superseding label record; prior label remains queryable in audit/history.

## 7. P0 — ML functional tests

### P0.18 CPU model build

Using synthetic images, build a route reference bank on CPU with a lightweight test backbone mode or packaged DINOv2 if feasible.

CI may use a deterministic tiny test encoder fixture, but production code path must be separately covered by a DINOv2 smoke test when weights are available.

### P0.19 Few-reference build

Exactly 16 reference-normal images allows research model build.

15 images fails readiness gate with a clear message.

### P0.20 Same-distribution vs perturbed

On deterministic synthetic fixtures, deliberately perturbed images must receive a higher median raw anomaly score than held-out same-distribution images.

This is a functional regression test only.

### P0.21 Route isolation

A model missing `THORACIC_LATERAL` must not score a thoracic lateral image using another route. Output must be unsupported/priority behavior.

### P0.22 Leave-one-out normal statistics

Verify self-matching is excluded enough that reference score distribution is not trivially zero.

### P0.23 Calibrator

Given synthetic labelled scores, logistic calibrator trains, serialises, reloads, and produces identical predictions within tolerance.

### P0.24 Bundle integrity

Modify one byte in a locked model artifact; verification must fail and inference must refuse to use bundle.

## 8. P0 — validation tests

### P0.25 Metric correctness

Use known labels/predictions to verify sensitivity, specificity, confusion matrix, ROC-AUC and PR-AUC.

### P0.26 Confidence intervals

Verify Wilson/bootstrap outputs on deterministic test data.

### P0.27 Clinical lock gate

With insufficient validation counts, normal lock must fail.

Research-only lock may work only when explicit test/dev override enabled and model is visibly labelled `RESEARCH`.

### P0.28 Target sensitivity failure

If configured sensitivity target cannot be achieved, lock gate fails instead of lowering target.

## 9. P0 — inference safety tests

### P0.29 Fail safe

Force feature-extractor exception; inference decision must not become `STANDARD_REVIEW`.

### P0.30 Study max aggregation

Study with one low-score view and one priority view => study `PRIORITY_REVIEW`.

### P0.31 Unsupported view aggregation

Study containing severe unsupported/QC image cannot become standard solely because another view scored low.

### P0.32 Forbidden clinical wording

Scan API responses/UI strings for inference conclusions. Do not use forbidden inference claims:

- normal
- no pathology
- disease free
- negative
- fracture detected
- scoliosis detected

The word `normal` may exist only in training/data-governance contexts such as `REFERENCE_NORMAL`, not as a patient-facing inference conclusion.

## 10. P0 — audit tests

### P0.33 Hash chain

Create 20 audit events; chain verifies.

Change historical payload in DB test fixture; chain verification fails.

### P0.34 Model actions audited

Build, validate, lock, activate and retire events all create audit records.

## 11. P0 — auth/security tests

### P0.35 Password hashing

Passwords stored only as Argon2id hashes.

### P0.36 RBAC

- auditor cannot mutate
- ML operator cannot perform admin-only user management
- radiologist can label but cannot change system networking settings

### P0.37 CSRF/session

Mutation without CSRF token/browser session rules is rejected.

### P0.38 Path traversal

Malicious filename/path input cannot escape configured storage root.

## 12. P0 — UI E2E

Playwright flow:

1. login
2. open synthetic study
3. label 16 images reference-normal
4. create and freeze dataset
5. start model build
6. wait/poll to completion
7. view model
8. create validation dataset
9. run validation
10. research lock in test mode
11. activate model
12. ingest a new synthetic image
13. view priority result
14. verify audit page contains events

## 13. P0 — Docker/offline tests

### P0.39 Clean compose

`docker compose up` from documented release starts all services without editing source code.

### P0.40 No runtime downloads

With Internet disconnected and Docker images/model asset already present, application starts and performs synthetic inference.

### P0.41 Release verification

`verify_release.sh` detects changed Docker image tar/model weight/manifest.

## 14. P1 — desirable tests

- DICOM compressed transfer syntax fixtures.
- DICOM SR creation test.
- Local webhook test.
- OIDC mock identity-provider integration.
- GPU DINOv2 inference benchmark.
- model bank build benchmark at 64/200 references.
- scanner/OOD fingerprinting tests.
- worker crash/recovery test.
- concurrent model-build job locking.

## 15. Performance test targets

These are engineering targets only.

On a single NVIDIA L4/A10-class GPU where available:

- 100-image route bank build should complete in minutes.
- one 518×518 image feature extraction/inference should target <2 seconds end-to-end after model warmup.

CPU fallback:

- functional inference should complete <10 seconds on a modern server CPU where practical.

Tests should report timing but not fail on shared CI hardware unless generous configurable limits are exceeded.

## 16. Test data policy

Repository test data must be synthetic and generated by code.

Do not commit downloaded public patient datasets.

Public dataset tests must be optional and activated only when a developer supplies the dataset path and accepts licence requirements.

## 17. Completion report expected from Codex

After implementation, Codex should report:

- repository tree summary
- exact startup command
- exact test command
- tests passed/failed
- any environmental limitation it encountered
- SHA-256 of packaged model asset manifest if created
- any scope item intentionally omitted only if explicitly optional in this specification

It must not claim clinical validation from synthetic or public data.
