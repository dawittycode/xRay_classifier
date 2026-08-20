# Validation guide

Create a route-specific reference dataset, freeze it, and build the local feature bank. Keep a separate frozen validation dataset grouped by pseudonymous study so multiple views cannot cross splits. Optional calibration uses locally labelled review outcomes and must not consume validation images.

Review sensitivity, specificity, ROC-AUC, PR-AUC, false-negative/false-positive counts and confidence intervals by route. Lock gates require configured sample counts, target sensitivity, no leakage, valid audit chain and verified bundle hashes. The research override is for software testing only and must not be presented as clinical validation.
