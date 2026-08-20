# Spine Triage AI — Low-Data ML Specification

## 1. ML objective

The model's job is **not pathology recognition**. It estimates how far an incoming spine radiograph deviates from a locally defined, radiologist-confirmed normal reference distribution and converts that signal into a triage priority.

This is deliberately designed for scarce labels.

## 2. Why this strategy

Conventional binary fine-tuning needs enough examples of both normal and many forms of abnormality. That is a poor fit when the customer cannot provide a large labelled dataset.

The default system instead uses:

- a powerful frozen generic visual backbone
- a small set of normal reference images
- patch-level nearest-neighbour comparison
- global out-of-distribution comparison
- optional calibration with a few abnormal examples

This makes adaptation mostly a feature-indexing operation rather than expensive model training.

## 3. Default backbone

### Production default

`facebookresearch/dinov2` standard ViT-S/14 pretrained backbone.

Expected model identifier in code:

```text
dinov2_vits14
```

Reasons:

- Apache-2.0 code and standard weights.
- frozen features work well for transfer/few-shot use.
- ViT-S is small enough for modest GPU/CPU environments.
- patch tokens are directly useful for local anomaly comparison.

Optional production profile:

```text
dinov2_vitb14
```

Use only when GPU memory/latency permits and local validation shows a meaningful benefit.

### Forbidden default production weights

- Meta XRay-DINO: non-commercial research licence.
- Microsoft RAD-DINO: do not make a production dependency because model-card use statements are research/not intended for clinical practice despite permissive file licence.

Backbones are loaded only through a manifest registry. The manifest includes exact file SHA-256 and licence ID.

## 4. Image resolution

Default backbone tensor:

```text
3 × 518 × 518
```

518 is divisible by DINOv2 patch size 14 (37 × 37 patches).

Do not crop the anatomical field merely to force a square. Preserve aspect and pad.

## 5. Route separation is mandatory

Build independent reference banks for:

- CERVICAL_AP
- CERVICAL_LATERAL
- THORACIC_AP
- THORACIC_LATERAL
- LUMBAR_AP
- LUMBAR_LATERAL

Never compare a lateral lumbar image to a cervical AP bank.

If a route has insufficient normal references, return `UNSUPPORTED_QC` or force priority review rather than silently falling back to another route.

## 6. Minimum client data

### Model-construction minimum

Per route:

- hard minimum: 16 confirmed-normal images
- usable pilot: 32–64
- preferred: 64–200
- strong local bank: 200+

The system should work technically at the low end because the backbone is frozen and each image contributes many patch embeddings.

### Abnormal images

Abnormal images are not required to create the initial memory bank.

If available:

- 10–20 abnormal cases: basic threshold sanity check only
- 20–50: useful calibration signal
- 50–100: better route calibration
- 100+: meaningful held-out route-level sensitivity estimation

### Critical distinction

Low data can be sufficient to **construct** a model. It is not automatically sufficient to **clinically validate** it.

The software must state this clearly.

## 7. Public-data role

Public data is used for:

1. engineering the pipeline before shipment
2. testing preprocessing/routing
3. optional public-bootstrap experiments
4. regression tests on non-client images where licences permit

The final site-specific anomaly bank should be built from the client's own confirmed-normal images because scanner, acquisition, positioning and population shifts are major sources of false anomaly signals.

## 8. Feature extraction

Use frozen DINOv2.

For each input image obtain:

- normalized CLS/global token
- normalized patch tokens
- optionally patch tokens from the final 2–4 transformer blocks

Default implementation should first use the final block only for simplicity and memory efficiency.

Expose config:

```yaml
backbone: dinov2_vits14
image_size: 518
feature_layer: last
normalize_features: true
patch_stride: native
```

## 9. Reference bank algorithm

Implement an in-repo algorithm inspired by AnomalyDINO/PatchCore without requiring those projects as runtime dependencies.

### 9.1 Per-reference image

For each image:

1. preprocess
2. apply foreground mask to patch grid
3. extract patch embeddings `P ∈ R^(n×d)`
4. L2-normalize rows
5. retain valid foreground patches
6. extract global embedding `g`

### 9.2 Patch sampling

At 518 × 518, one image has 1,369 patch positions before masking.

With only 64 references this is manageable but still redundant.

Default patch sampling:

- deterministic grid/foreground sampling
- keep at most 512 patches per image after foreground filtering
- preserve spatial diversity rather than purely random sampling
- seed fixed in model config

### 9.3 Coreset

After collecting route patches:

- if total patches <= 50,000: keep all
- otherwise reduce to default 10,000–25,000 prototypes per route

Implement deterministic greedy k-center approximation or mini-batch k-means medoid/prototype selection.

For v1, performance/reliability is more important than recreating the exact PatchCore paper.

Store float16 vectors on disk where validated; convert to float32 for scoring if necessary.

### 9.4 Nearest neighbour index

Preferred:

- FAISS `IndexFlatL2` for exact search on moderate reference banks.

Fallback:

- chunked PyTorch `torch.cdist`
- scikit-learn `NearestNeighbors`

The product must work even if FAISS is unavailable.

## 10. Patch anomaly score

For query patch vectors `q_i`, calculate distance to nearest reference prototype:

```text
d_i = min_j ||q_i - r_j||²
```

Do not use `max(d_i)` directly because a single marker/noise patch can dominate.

Default image patch score:

```text
patch_score = mean(top 1% of valid patch distances)
```

Configurable range:

- top 0.5%
- top 1%
- top 2%
- 99.5th percentile

Select using local calibration; default top-1%-mean.

Also generate a low-resolution anomaly heatmap from patch distances for engineering/debug UI, but label it **non-diagnostic attention map**. Do not claim lesion localization.

## 11. Global/OOD score

Patch anomalies alone can fail on whole-image distribution shifts.

For each route reference set, calculate global embeddings `g`.

Estimate:

- mean vector
- shrinkage covariance using Ledoit-Wolf when reference count permits

Global score:

```text
global_score = Mahalanobis(g_query, reference_distribution)
```

If covariance is unstable due to very few samples, fall back to cosine distance from the route centroid and nearest reference global embedding.

## 12. QC/OOD rules

Hard QC failures:

- unsupported modality
- unreadable pixels
- severe saturation
- extreme aspect ratio not seen in route
- routing failure
- foreground fraction outside safe bounds

Hard QC failure output:

```text
UNSUPPORTED_QC
```

and route the study to priority review.

Do not let a bad-quality image receive a low/reassuring anomaly score.

## 13. Combined raw anomaly score

Before labelled calibration, normalise route scores using leave-one-out scores from the normal references.

For each reference image, score it while excluding its own patches/global vector from the bank where practical.

Calculate robust normal statistics:

- median
- MAD
- q95
- q99

Transform:

```text
z_patch = robust_z(patch_score)
z_global = robust_z(global_score)
raw_score = 0.75 * z_patch + 0.25 * z_global
```

Weights are configurable. Defaults prioritise patch deviation.

Do not tune dozens of free parameters on a tiny client dataset.

## 14. Threshold without abnormal labels

If the client has no abnormal calibration data, permit a **research-only** threshold:

```text
threshold = q99 of leave-one-out normal raw scores
```

or more conservatively q97.5/q99 depending desired worklist volume.

The resulting model must not be lockable as a clinically validated version solely from this step.

UI wording:

> Threshold estimated from normal-reference distribution. Sensitivity to true abnormalities has not been established locally.

## 15. Calibration with few abnormal labels

If at least 20 locally labelled abnormal-review images are available, fit a compact calibrator using features:

```text
[
  raw_score,
  patch_score,
  global_score,
  qc_features subset
]
```

Default calibrator:

- `LogisticRegression`
- L2 regularisation
- class weights balanced
- feature standardisation learned only on calibration split

Do not train a deep network here.

If sample count is very small, reduce features to `raw_score` only.

Calibration output:

```text
p_review = P(abnormal-review | model features)
priority_score = 100 * p_review
```

The UI may call this a calibrated priority score, not disease probability.

## 16. Threshold selection with labelled calibration data

Primary operational goal is high sensitivity/recall for abnormal-review cases.

Allow administrator/radiologist to choose an operating target, e.g.:

- 95% sensitivity target
- 97% sensitivity target
- 98% sensitivity target
- 99% sensitivity target

Do not hard-code a clinical claim.

Algorithm:

1. sort candidate thresholds
2. select threshold achieving target sensitivity on calibration data
3. among thresholds satisfying target, prefer higher specificity
4. display resulting counts and confidence intervals

If target cannot be achieved, fail the gate instead of silently lowering the target.

## 17. Optional frozen-feature supervised head

Implement but disable by default.

Activation conditions:

- at least 100 labelled cases total for a route
- both classes represented
- administrator explicitly enables it

Model:

- CLS embedding + pooled patch embedding
- logistic regression or linear layer
- frozen DINO backbone
- no full backbone fine-tuning

This head may be ensembled with anomaly scores:

```text
combined = w_ad * anomaly_calibrated + w_cls * classifier_probability
```

Default `w_cls = 0` until local validation proves benefit.

Do not add LoRA/full fine-tuning to v1.

## 18. Few-shot augmentation

Because abnormalities can involve geometry/alignment, avoid augmentations that could teach the model that pathology-like geometry is normal.

Allowed conservative reference augmentation:

- mild gamma/contrast variation
- small additive Gaussian noise
- small intensity scaling

Disabled by default:

- horizontal flip
- elastic deformation
- large rotation
- aggressive crop
- CutPaste
- perspective warp

If rotation augmentation is used in experimentation, cap at ±2° and validate carefully. Default is no geometric augmentation.

## 19. Route-specific small-data stability

When a route has very few normals, include a bootstrap stability check:

For K repetitions:

1. sample 80% of reference images
2. rebuild a temporary bank
3. score the held-out 20%
4. estimate variance of score distribution

If threshold/score distribution varies excessively between resamples, mark route readiness `UNSTABLE_REFERENCE_SET`.

Default K = 20 for 16–63 references; K = 10 otherwise.

This is cheap because features are already cached.

## 20. Scanner/site shift

Store non-PHI acquisition fingerprints when available:

- manufacturer
- model name
- rows/columns
- pixel spacing bucket
- view
- route

If a new scanner/acquisition profile is outside the reference distribution, elevate `global/OOD` contribution or flag `UNSUPPORTED_QC` until local normals from that scanner are added.

Do not require scanner metadata to identify a patient.

## 21. Validation split rules

No patient/study may cross splits.

If multiple views from one study exist, all must remain in the same split.

Enforce by pseudonymous study ID.

Never construct reference bank from validation images.

Never fit calibrator on validation images.

## 22. Validation metrics

When both labels exist:

- sensitivity/recall
- specificity
- false-negative count/rate
- false-positive count/rate
- ROC-AUC
- PR-AUC
- balanced accuracy (secondary)
- confusion matrix

For sensitivity and specificity, calculate 95% confidence intervals using Wilson score or bootstrap.

Bootstrap metrics with study-level resampling, not image-level resampling when studies contain multiple images.

At least 2,000 bootstrap samples for report mode; configurable lower count for dev tests.

## 23. Clinical lock gates

Separate software implementation readiness from clinical/regulatory readiness.

The application should implement configurable lock gates. Conservative defaults:

- validation dataset is frozen
- no split leakage
- minimum abnormal validation studies configurable, default 100
- minimum non-abnormal validation studies configurable, default 200
- target sensitivity configured
- observed sensitivity >= target
- lower 95% CI threshold can be required by client policy
- no unsupported routes are silently scored
- audit chain valid
- bundle hashes valid
- administrator + clinical approver required to lock

For demos/tests, a separate `ALLOW_RESEARCH_LOCK=true` setting may reduce counts, visibly branding the model `RESEARCH`.

Never allow research override to be mistaken for a clinical lock.

## 24. Public bootstrap experiments

The India-side engineering team may use commercially cleared public data to test the pipeline.

Recommended candidates in source registry:

- CSXA cervical spine X-ray atlas — 4,963 images, CC BY 4.0.
- Fraiwan vertebra X-ray dataset — 338 subjects, CC BY 4.0.
- optional additional CC BY sources after legal/provenance review.

Public data can be used to:

- test normal bank creation
- test anomaly score separation
- develop routing
- train an optional non-clinical demo/seed classifier

The shipped local model must still be rebuilt/calibrated using the client's own data.

## 25. Synthetic functional test strategy

The repo must contain no patient images.

Generate synthetic DICOM radiographs programmatically:

- grayscale spine-like vertical structures
- AP and lateral-like deterministic patterns
- configurable noise/contrast
- synthetic anomaly variants: missing block, high-intensity patch, geometric discontinuity

These images are only for software functionality tests, not model-quality claims.

Tests should prove:

- reference bank builds
- same-distribution synthetic image scores lower than deliberately perturbed image in a deterministic fixture
- result aggregation works

Do not present synthetic test performance as medical accuracy.

## 26. Performance targets

Functional engineering target on a single NVIDIA L4/A10-class GPU:

- feature extraction: comfortably interactive/batch capable
- model bank build for 100 reference images/route: minutes, not hours
- single image inference: target <2 seconds including preprocessing on GPU; <10 seconds CPU acceptable for fallback

These are engineering targets, not guaranteed clinical service levels.

## 27. Reproducibility

Every model build records:

- seed
- backbone hash
- code commit
- preprocessing version
- feature config
- patch selection algorithm/config
- reference dataset manifest hash
- calibration dataset manifest hash
- Python/library versions
- GPU/CPU device info

Rebuilding from the same data/config must reproduce equivalent model artifacts within documented numerical tolerance.

## 28. ML failure philosophy

Prefer false escalation over false reassurance.

If:

- route unknown
- model missing route
- DICOM parse questionable
- QC severe
- feature extractor fails
- model bundle hash invalid
- scanner OOD severe

then return `UNSUPPORTED_QC`/priority-review behavior and log an operational event.

Never default to `STANDARD_REVIEW` on an ML/system error.
