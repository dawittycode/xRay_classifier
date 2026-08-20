# Notices and model/data lineage

The product implementation uses FastAPI, SQLAlchemy, Alembic, pydicom, pynetdicom, NumPy, scikit-learn, Pillow, Argon2 and React ecosystem components under their respective upstream licences.

The production backbone default is standard DINOv2 ViT-S/14 under Apache-2.0, but no weight file is distributed in this source repository. A client must add an approved asset and hash it in `model_assets/manifest.json`. XRay-DINO, RAD-DINO, VinDr-derived weights, non-commercial benchmark assets and GPL SpineFM code are excluded from the default product.

Public dataset preparation scripts record provenance for manually supplied CSXA and Fraiwan copies. The repository contains synthetic DICOM fixtures only.
