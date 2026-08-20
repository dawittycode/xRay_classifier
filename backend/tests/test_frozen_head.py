from __future__ import annotations

import numpy as np
import pytest
from spine_ai.ml.calibration.frozen_head import FrozenFeatureHead


def test_frozen_feature_head_is_gated_and_reproducible(tmp_path) -> None:
    rng = np.random.default_rng(7)
    embeddings = rng.normal(size=(100, 8))
    labels = np.asarray([0] * 50 + [1] * 50)
    with pytest.raises(ValueError, match="disabled"):
        FrozenFeatureHead.fit(embeddings, labels)
    head = FrozenFeatureHead.fit(embeddings, labels, enabled=True)
    output = tmp_path / "head.json"
    head.save(output)
    loaded = FrozenFeatureHead.load(output)
    assert np.allclose(head.predict_probability(embeddings), loaded.predict_probability(embeddings))
