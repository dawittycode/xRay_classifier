from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class ScoreCalibrator:
    model: LogisticRegression
    mean: np.ndarray
    scale: np.ndarray
    threshold: float = 0.5

    def predict_probability(self, features: np.ndarray) -> np.ndarray:
        values = (np.asarray(features, dtype=np.float64) - self.mean) / self.scale
        return self.model.predict_proba(values)[:, 1]

    def save(self, path: Path) -> None:
        payload = {
            "coef": self.model.coef_.tolist(),
            "intercept": self.model.intercept_.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "threshold": self.threshold,
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ScoreCalibrator:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = LogisticRegression()
        model.classes_ = np.asarray([0, 1])
        model.coef_ = np.asarray(payload["coef"], dtype=np.float64)
        model.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
        model.n_features_in_ = model.coef_.shape[1]
        return cls(
            model,
            np.asarray(payload["mean"]),
            np.asarray(payload["scale"]),
            float(payload.get("threshold", 0.5)),
        )


def fit_calibrator(features: np.ndarray, labels: np.ndarray) -> ScoreCalibrator:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(np.unique(y)) != 2:
        raise ValueError("calibration requires both review classes")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=7)
    model.fit((x - mean) / scale, y)
    return ScoreCalibrator(model, mean, scale)


def select_sensitivity_threshold(labels: np.ndarray, probabilities: np.ndarray, target: float) -> float:
    y = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    positives = scores[y == 1]
    if positives.size == 0:
        raise ValueError("threshold selection requires abnormal-review calibration cases")
    candidates = np.unique(np.concatenate(([0.0], scores, [1.0])))
    valid = [threshold for threshold in candidates if float(np.mean(positives >= threshold)) >= target]
    if not valid:
        raise ValueError("configured sensitivity target cannot be achieved")
    return float(max(valid))
