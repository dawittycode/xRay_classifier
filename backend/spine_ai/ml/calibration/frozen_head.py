from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class FrozenFeatureHead:
    """Optional linear review-priority head over frozen embeddings."""

    model: LogisticRegression
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, embeddings: np.ndarray, labels: np.ndarray, enabled: bool = False) -> FrozenFeatureHead:
        values = np.asarray(embeddings, dtype=np.float64)
        targets = np.asarray(labels, dtype=np.int64)
        if not enabled:
            raise ValueError("frozen-feature supervised head is disabled")
        if len(targets) < 100 or len(np.unique(targets)) != 2:
            raise ValueError("frozen-feature head requires at least 100 labelled cases and both review classes")
        mean = values.mean(axis=0)
        scale = np.maximum(values.std(axis=0), 1e-6)
        model = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=7
        ).fit((values - mean) / scale, targets)
        return cls(model, mean, scale)

    def predict_probability(self, embeddings: np.ndarray) -> np.ndarray:
        values = (np.asarray(embeddings, dtype=np.float64) - self.mean) / self.scale
        return self.model.predict_proba(values)[:, 1]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "coef": self.model.coef_.tolist(),
                    "intercept": self.model.intercept_.tolist(),
                    "mean": self.mean.tolist(),
                    "scale": self.scale.tolist(),
                    "classes": self.model.classes_.tolist(),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> FrozenFeatureHead:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = LogisticRegression()
        model.classes_ = np.asarray(payload["classes"], dtype=np.int64)
        model.coef_ = np.asarray(payload["coef"], dtype=np.float64)
        model.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
        model.n_features_in_ = model.coef_.shape[1]
        return cls(model, np.asarray(payload["mean"]), np.asarray(payload["scale"]))
