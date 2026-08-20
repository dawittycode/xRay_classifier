# Spine Triage AI — India Pre-Shipment Tuning Playbook

## 1. Goal

Before shipment, prove that the complete ML pipeline is technically stable on real spine radiographs **without creating a clinical model that depends on the Australian customer's data**.

Pre-shipment work should answer:

- Does DICOM/image preprocessing behave correctly across realistic spine X-rays?
- Which DINOv2 feature configuration is stable?
- How many normal references are needed before scores stabilise?
- Which patch-score aggregation is least sensitive to text, borders and positioning?
- Does route separation materially reduce false alarms?
- Do calibration and validation reports work end-to-end?
- Does the software remain useful at 16/32/64 reference images?

Do not optimise for a headline accuracy number on one public dataset.

## 2. Data tiers

### Tier A — commercially permissive engineering data

Primary:

- CSXA: 4,963 cervical X-rays, CC BY 4.0.
- Fraiwan vertebra X-rays: 338 subjects, CC BY 4.0.

Optional only after provenance review:

- additional CC BY spine X-ray datasets.
- NHANES II for representation/preprocessing experiments after documenting reuse basis.

### Tier B — research-only benchmark data

If licence/organisation policy permits internal research, these may be used to compare algorithms but **must not contaminate distributed weights/artifacts**:

- VinDr-SpineXR.
- other NC/research-only medical anomaly datasets.

Keep Tier B in a physically/logically separate workspace and never package artifacts from it.

## 3. Do not ship a public-data anomaly bank as the clinical default

A memory bank built from public images will encode foreign scanners, positioning practices and populations. It may be useful as a demo but creates site-shift risk.

The commercial release should include:

- standard approved DINOv2 backbone weights
- preprocessing code/defaults
- route definitions
- anomaly algorithm/defaults
- synthetic demo model if needed

It should **not activate a public patient-image reference bank for clinical inference**.

The AU client creates the active route banks locally.

## 4. Pre-shipment experiment matrix

Implement a reproducible experiment runner producing CSV/JSON + markdown summary.

For each suitable public dataset and clean binary normal/abnormal mapping available under its licence, evaluate:

### Reference-shot counts

```text
4, 8, 16, 32, 64, 128
```

4/8 are research stress tests. Product hard minimum remains 16.

### Backbone

```text
dinov2_vits14
dinov2_vitb14   # optional comparison
```

### Patch aggregation

```text
top_0.5pct_mean
top_1pct_mean
top_2pct_mean
p99
```

### Bank prototype count

```text
all_if_small
5k
10k
25k
```

### Global score

```text
off
centroid_cosine
mahalanobis_shrinkage
```

Keep the search deliberately small. Do not conduct huge hyperparameter sweeps that overfit public data.

## 5. Recommended default selection criterion

Do not choose config solely by highest AUROC.

Rank configs by:

1. performance stability across random reference subsets
2. low false-negative rate on the public abnormal subset where labels are trustworthy
3. low variance between 32/64/128-reference settings
4. robustness to mild intensity/scanner-like transforms
5. inference/memory cost
6. AUROC/PR-AUC as secondary summary metrics

Prefer a slightly lower-scoring configuration if it is much more stable under few-shot resampling.

## 6. Simulate site shift

Create deterministic test domains from public images:

- gamma shift
- contrast shift
- mild Gaussian noise
- resolution downsample/upsample
- small pixel-spacing-like scale changes
- JPEG-like compression only for robustness testing, not as canonical preprocessing

Do not use geometric deformations that resemble spinal abnormality.

Measure how much normal-score distribution shifts.

This informs the global/OOD threshold and scanner onboarding warning.

## 7. Simulate low-data Australian onboarding

For every public benchmark route where enough data exists:

1. Select 16 normal reference images.
2. Build bank.
3. Score held-out normal/abnormal set.
4. Repeat 20 random seeds.
5. Repeat for 32, 64 and 128 references.
6. Plot metric/threshold variance against reference count.

Expected product output from this experiment is a statement like:

> Engineering stability improved substantially between 16 and 64 references; 16 remains supported as experimental minimum, while 64+ is the recommended local onboarding target.

Do not hard-code this conclusion until actual experiments are run.

## 8. Public-data supervised benchmark

Where a dataset offers a clean, defensible normal-vs-abnormal label, train only a frozen-feature logistic regression head as a benchmark.

Compare:

- anomaly-only
- frozen classifier-only
- simple ensemble

Do not make the supervised head the v1 default unless it consistently improves few-shot external/generalisation behaviour.

## 9. Preprocessing ablations

Evaluate only the decisions most likely to matter:

- VOI LUT/window vs percentile fallback
- 224 vs 518 input (518 preferred if useful)
- outer-border suppression on/off
- foreground masking on/off
- DINO final layer vs mean/concat of final layers

Keep a written rationale for selected defaults in `docs/ML_ENGINEERING_REPORT.md`.

## 10. Required pre-shipment outputs

The India engineering repo/build process should generate:

```text
artifacts/pre_ship/
├─ experiment_manifest.json
├─ config_rankings.csv
├─ few_shot_stability.csv
├─ domain_shift_results.csv
├─ selected_defaults.json
├─ ML_ENGINEERING_REPORT.md
└─ plots/
```

No patient dataset files should be copied into the release folder.

## 11. Selected-default freeze

After experiments:

1. choose defaults
2. record exact public datasets/licences used
3. record code commit
4. record standard DINOv2 backbone SHA-256
5. freeze `selected_defaults.json`
6. run all tests
7. package release

Changing a default after this requires rerunning the relevant regression experiments.

## 12. AU onboarding workflow with little data

Recommended first client onboarding per route:

### Step 1 — collect 16 confirmed-normal images

Allows system to build an **experimental route** immediately.

### Step 2 — grow toward 64 normal images

The UI should actively request diverse examples across:

- scanner/acquisition profile
- patient size/body habitus where available without sensitive attributes
- routine positioning variation
- exposure variation

### Step 3 — add any abnormal-review examples available

Even 20–50 can improve threshold calibration, but do not use them as final validation if they were used to tune threshold.

### Step 4 — keep a separate prospective validation queue

Every newly reviewed case can be marked for later validation without entering the reference bank.

### Step 5 — continuously accumulate validation evidence

The client can get useful research/pilot scoring early while building a stronger validation cohort over time.

This separates **small-data adaptation** from **larger evidence accumulation**.

## 13. Data-efficient active review feature

Implement a dataset-curation helper that ranks unlabeled historical images for human review based on diversity, not suspected pathology.

Algorithm:

1. extract frozen global DINO embeddings for unlabeled images locally
2. cluster per route using k-means/k-medoids
3. select images nearest cluster centroids
4. present them as `Reference diversity candidates`
5. radiologist decides whether each is truly suitable as `REFERENCE_NORMAL`

This helps the client build a diverse 64-image bank without manually inspecting thousands of random cases.

Do **not** auto-label these images normal.

## 14. Optional report-derived candidate labels

If the client has historical radiology reports, implement only an extension interface in v1, not a required feature.

Future local workflow may use a client-controlled NLP model/rules to propose candidate labels from reports, but a radiologist must confirm labels used for reference/validation.

Do not send reports to external LLM APIs.

## 15. Recommended public-data downloader policy

Do not make the main app download datasets.

Developer scripts should accept manually obtained dataset paths:

```bash
python scripts/datasets/prepare_csxa.py --input /secure/devdata/csxa --output /secure/derived/csxa
python scripts/datasets/prepare_fraiwan.py --input /secure/devdata/fraiwan --output /secure/derived/fraiwan
```

Each script must:

- verify expected files
- create a SHA-256 manifest
- copy/derive only what experiment runner needs
- write `dataset_provenance.json`
- preserve attribution/licence metadata

## 16. Success criterion before shipping

Do not delay shipment waiting for a perfect public-data score.

Ship when:

- all software acceptance tests pass
- preprocessing is stable on multiple real public radiograph datasets
- few-shot bank construction is stable at the chosen recommended reference count
- selected defaults are reproducible
- failure modes are fail-safe
- no restricted model/data artifact enters the release
- offline deployment works

Clinical performance is established by the Australian client on local data after deployment.
