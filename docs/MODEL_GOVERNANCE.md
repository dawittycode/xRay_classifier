# Model governance

The model bundle is immutable and contains manifest, hashes, preprocessing and routing versions, route banks, score statistics, thresholds, provenance hashes, and intended-use restrictions. A change creates a new semantic version.

Six route banks are independent. Per-route reference readiness is reported as `<16`, `16–63`, `64–199`, or `>=200` reference images. These are engineering readiness bands, not clinical safety guarantees. A validation set is frozen and held out from both bank construction and calibration. Research lock is visibly separate from a client-authorised locked model.

The production default is standard Apache-2.0 DINOv2 ViT-S/14, supplied as an approved offline asset. The repository does not ship a public-data bank or restricted research weights.
