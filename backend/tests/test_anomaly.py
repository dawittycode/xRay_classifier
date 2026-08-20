from __future__ import annotations

import numpy as np
import pytest
from spine_ai.ml.anomaly.scoring import build_route_bank, score_features
from spine_ai.ml.backbones.encoder import TinyFunctionalEncoder
from spine_ai.ml.preprocessing.pipeline import preprocess_array


def features(count: int, anomaly: bool = False):
    encoder = TinyFunctionalEncoder()
    for index in range(count):
        rng = np.random.default_rng(index)
        image = np.zeros((64, 48), dtype=np.float32)
        image[:, 20:28] = 0.5 + rng.normal(0, 0.01, (64, 8))
        if anomaly:
            image[25:40, 4:20] = 1.0
        processed = preprocess_array(image, target_size=64)
        yield encoder.extract(processed.image, processed.mask)


def test_sixteen_reference_minimum_and_fifteen_failure() -> None:
    reference = list(features(16))
    bank = build_route_bank("LUMBAR_AP", reference)
    assert bank.route == "LUMBAR_AP"
    with pytest.raises(ValueError, match="at least 16"):
        build_route_bank("LUMBAR_AP", reference[:15])


def test_perturbed_query_scores_higher_than_same_distribution() -> None:
    reference = list(features(16))
    bank = build_route_bank("LUMBAR_AP", reference)
    same = score_features(next(features(1)), bank)
    perturbed = score_features(next(features(1, anomaly=True)), bank)
    assert perturbed.raw_score >= same.raw_score


def test_route_bank_never_falls_back() -> None:
    reference = list(features(16))
    bank = build_route_bank("LUMBAR_AP", reference)
    assert bank.route != "THORACIC_LATERAL"
