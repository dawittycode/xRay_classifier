# ML engineering report

The selected software default is a frozen standard DINOv2 ViT-S/14 feature extractor with `518 x 518` preprocessing, route-specific patch nearest-neighbour banks, top-1%-mean patch aggregation and Ledoit-Wolf Mahalanobis global/OOD scoring with a centroid/nearest fallback for very small banks. Each reference contributes at most 512 spatially distributed patches; banks above 50,000 patches use deterministic mini-batch prototype reduction. Optional route calibration uses standardised logistic regression, and the frozen-feature supervised head is disabled unless explicitly enabled with at least 100 labelled cases and both review classes.

The tiny encoder is only a deterministic software-test fixture. Public engineering experiments are opt-in and accept manually supplied, licence-cleared paths; patient dataset files are never copied into a release. Local clinical validation determines whether a configuration is suitable for the Australian site.
