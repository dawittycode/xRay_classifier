# Spine Triage AI — Research and Source Registry

This file records the primary repositories/datasets that informed the implementation. It is not a licence opinion. Before commercial distribution, preserve upstream notices and have final model/data lineage reviewed.

## A. Preferred software/building blocks

### 1. Meta DINOv2

- Repository: https://github.com/facebookresearch/dinov2
- Purpose: frozen vision feature backbone.
- Standard DINOv2 code and standard model weights: Apache-2.0 according to repository/model card.
- Important distinction: newer **XRay-DINO** weights in the same repository are released under a FAIR/X-Ray non-commercial research licence. Do not use XRay-DINO in the commercial default.
- Implementation decision: ship an approved standard `dinov2_vits14` weight asset with exact SHA-256 and licence notice; no runtime download.

### 2. AnomalyDINO

- Repository: https://github.com/dammsi/AnomalyDINO
- Paper/code purpose: patch-based few-shot anomaly detection using DINOv2.
- Licence: Apache-2.0 repository.
- Research relevance: repository demonstrates 1/2/4/8/16-shot normal-reference settings.
- Implementation decision: use the design idea, but implement the required route-specific algorithm in this product rather than adding a fragile runtime dependency.

### 3. anomalib

- Repository: https://github.com/open-edge-platform/anomalib
- Purpose: broad anomaly-detection reference implementations including PatchCore and EfficientAD.
- Licence: Apache-2.0.
- Relevant implementation: PatchCore stores representative pretrained patch features and scores queries using nearest-neighbour distances.
- Implementation decision: reference architecture/benchmarks; product may optionally use components, but core implementation should remain small and auditable.

### 4. MONAI

- Repository: https://github.com/Project-MONAI/MONAI
- Purpose: medical-imaging deep-learning toolkit.
- Licence: Apache-2.0.
- Implementation decision: do not make MONAI mandatory if pydicom/PyTorch suffice, but it is an acceptable dependency for medical transforms/utilities that materially reduce risk.

### 5. pydicom

- Repository: https://github.com/pydicom/pydicom
- Purpose: DICOM read/modify/write in Python.
- Licence: MIT (with documented third-party portions).
- Implementation decision: mandatory DICOM file parser.

### 6. pynetdicom

- Repository: https://github.com/pydicom/pynetdicom
- Purpose: DICOM networking in Python.
- Licence: MIT.
- Implementation decision: implement C-ECHO/C-STORE directly and avoid forcing an Orthanc dependency in v1.

### 7. highdicom

- Repository: https://github.com/ImagingDataCommons/highdicom
- Purpose: higher-level DICOM transformations and derived objects including Structured Reports.
- Licence: MIT.
- Implementation decision: use where appropriate for robust pixel transforms / DICOM SR adapter.

### 8. OHIF Viewer

- Repository: https://github.com/OHIF/Viewers
- Purpose: DICOM viewer.
- Licence: MIT.
- Implementation decision: not mandatory for v1. If later full diagnostic-grade image viewing is desired, integrate as a separate client-side viewer instead of recreating a radiology viewer.

### 9. Orthanc

- Official ecosystem: https://github.com/orthanc-server
- Purpose: DICOM server/PACS gateway.
- Core historically GPL; DICOMweb plugin AGPL.
- Implementation decision: do not make Orthanc a bundled proprietary runtime dependency in v1. Support integration with a client's existing Orthanc/PACS if present. Use pynetdicom for the product's minimal C-STORE SCP.

## B. Spine X-ray datasets

### 1. Cervical Spine X-ray Atlas (CSXA)

- Scientific Data article: https://www.nature.com/articles/s41597-024-03383-0
- Public mirror card found at: https://huggingface.co/datasets/MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0
- Approximate content: 4,963 raw cervical X-ray PNG images and 4,963 JSON annotations; age/gender and cervical quantitative annotations/classifications.
- Licence shown: CC BY 4.0.
- Product use: strong candidate for India-side engineering, cervical routing/preprocessing, and a commercially attributable public bootstrap experiment.
- Do not redistribute dataset files in product repo.

### 2. Fraiwan/Audat/Manasreh vertebra X-ray dataset

- Dataset: https://data.mendeley.com/datasets/xkt857dsxk/1
- DOI: 10.17632/xkt857dsxk.1
- Content: 338 subjects; 71 normal, 79 spondylolisthesis, 188 scoliosis.
- Licence: CC BY 4.0.
- Product use: small supplementary abnormal/normal engineering set and functional binary-separation experiments.

### 3. Spondylolisthesis Vertebral Landmark dataset

- Dataset: https://data.mendeley.com/datasets/5jdfdgp762
- Content described: 716 sagittal lumbar spine X-rays sourced from proprietary + BUU-LSPINE, curated 698 annotations, landmarks/bounding boxes.
- Licence shown on Mendeley page: CC BY 4.0.
- Product use: optional lumbar localisation/routing research. Verify provenance/redistribution scope for every constituent before using derived weights commercially.

### 4. NHANES II cervical/lumbar spine radiographs

- CDC: https://wwwn.cdc.gov/nchs/data/nhanes2/NH2_Xray.htm
- Current release: 17,075 TIFF files; cervical and lumbar.
- Age: acquired 1976–1980 and later digitised.
- Product use: useful large engineering/self-supervised corpus, but old acquisition domain differs from modern digital radiography. Treat as a separate provenance/licence review item before shipping derived weights.

### 5. VinDr-SpineXR

- PhysioNet: https://physionet.org/content/vindr-spinexr/
- Dataset/paper: around 10,466 spine radiographs from 5,000 studies, 13 abnormality categories and `No finding` annotations.
- Current PhysioNet restricted licence language is for lawful scientific research.
- Product decision: **do not ship VinDr-derived weights/data in the commercial product by default**. Use only after explicit licence/permission review. It is valuable as an academic performance reference.

## C. Spine-specific repositories reviewed

### SpineFM

- Repository: https://github.com/sjsimons/SpineFM
- Purpose: foundation-model-based spine X-ray segmentation, with NHANES II/CSXA references.
- Licence: GPL-3.0.
- Product decision: research/reference only; do not copy GPL code into a proprietary codebase unless business licensing strategy deliberately allows it.

### VinDr-SpineXR paper baseline

- Paper reports image-level abnormality classification AUROC around 88.6% on its own held-out test set.
- Important interpretation: this is a dataset-specific supervised baseline, not an expected performance guarantee for an Australian client's site.

## D. Medical anomaly-detection research reviewed

### BMAD

- Repository: https://github.com/DorisBao/BMAD
- Purpose: benchmark for medical anomaly detection across multiple domains.
- Licence: CC BY-NC-SA for the benchmark repository/data packaging context.
- Product use: research reference only; not a commercial runtime dependency.

### MedIAnomaly

- Repository: https://github.com/caiyu6666/MedIAnomaly
- Purpose: comparative study/benchmark of anomaly detection in medical images.
- Product use: methodological reference.

### Q-Former Autoencoder (QFAE)

- Repository: https://github.com/emirhanbayar/QFAE
- Purpose: medical anomaly detection using frozen foundation-model features + reconstruction bottleneck.
- Product decision: interesting secondary benchmark, but too much additional model complexity for v1 compared with direct few-shot nearest-neighbour scoring.

## E. Explicit repository decisions

### Use

- standard DINOv2
- pydicom
- pynetdicom
- highdicom
- FastAPI/SQLAlchemy/PyTorch ecosystem

### Reimplement the small needed concept instead of depending on

- AnomalyDINO runtime
- PatchCore runtime

This keeps product surface area smaller while preserving the core proven design pattern.

### Do not use in default commercial product

- Meta XRay-DINO weights
- Microsoft RAD-DINO as clinical production dependency without separate legal/use review
- VinDr-derived weights
- non-commercial BMAD data
- GPL SpineFM code inside proprietary application

## F. Attribution/provenance file expected in final repository

Codex must create `NOTICE.md` and a machine-readable `model_assets/manifest.json` that lists all distributed model/software assets and licences.

Every public dataset imported for engineering must have a local `dataset_provenance.json` generated by import scripts.
