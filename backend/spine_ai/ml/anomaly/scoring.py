from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spine_ai.ml.backbones.encoder import FeatureSet


def _mad(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)))


def robust_z(value: float, values: np.ndarray) -> float:
    median = float(np.median(values))
    scale = max(1.4826 * _mad(values), 1e-6)
    return max(0.0, (value - median) / scale)


@dataclass
class RouteBank:
    route: str
    patches: np.ndarray
    globals: np.ndarray
    patch_scores: np.ndarray
    global_scores: np.ndarray
    raw_scores: np.ndarray
    threshold: float
    patch_weight: float = 0.75
    global_weight: float = 0.25

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "memory_bank.npy", self.patches.astype(np.float32))
        np.save(directory / "global_bank.npy", self.globals.astype(np.float32))
        (directory / "normal_score_stats.json").write_text(
            json.dumps(
                {
                    "route": self.route,
                    "patch_scores": self.patch_scores.tolist(),
                    "global_scores": self.global_scores.tolist(),
                    "raw_scores": self.raw_scores.tolist(),
                    "threshold": self.threshold,
                    "patch_weight": self.patch_weight,
                    "global_weight": self.global_weight,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> RouteBank:
        stats = json.loads((directory / "normal_score_stats.json").read_text(encoding="utf-8"))
        return cls(
            route=str(stats["route"]),
            patches=np.load(directory / "memory_bank.npy"),
            globals=np.load(directory / "global_bank.npy"),
            patch_scores=np.asarray(stats["patch_scores"], dtype=np.float32),
            global_scores=np.asarray(stats["global_scores"], dtype=np.float32),
            raw_scores=np.asarray(stats["raw_scores"], dtype=np.float32),
            threshold=float(stats["threshold"]),
            patch_weight=float(stats.get("patch_weight", 0.75)),
            global_weight=float(stats.get("global_weight", 0.25)),
        )


@dataclass(frozen=True)
class Score:
    patch_score: float
    global_score: float
    raw_score: float
    priority_score: float
    decision: str
    heatmap: np.ndarray
    rationale: dict[str, str]


def _nearest(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    if query.size == 0 or bank.size == 0:
        raise ValueError("empty feature bank")
    q = query.astype(np.float32)
    b = bank.astype(np.float32)
    distances = np.sum((q[:, None, :] - b[None, :, :]) ** 2, axis=2)
    return distances.min(axis=1)


def patch_score(distances: np.ndarray, aggregation: str = "top_1pct_mean") -> float:
    if distances.size == 0:
        raise ValueError("no valid patches")
    values = np.sort(np.asarray(distances, dtype=np.float32))[::-1]
    if aggregation == "p99":
        return float(np.percentile(values, 99))
    fraction = {"top_0.5pct_mean": 0.005, "top_1pct_mean": 0.01, "top_2pct_mean": 0.02}.get(aggregation, 0.01)
    count = max(1, int(np.ceil(values.size * fraction)))
    return float(np.mean(values[:count]))


def global_distance(query: np.ndarray, bank: np.ndarray) -> float:
    query = query.astype(np.float32)
    bank = bank.astype(np.float32)
    if bank.shape[0] >= 16:
        from sklearn.covariance import LedoitWolf

        estimator = LedoitWolf().fit(bank)
        delta = query - estimator.location_
        return float(np.sqrt(max(float(delta @ estimator.precision_ @ delta), 0.0)))
    centroid = bank.mean(axis=0)
    cosine = 1.0 - np.dot(query, centroid) / (np.linalg.norm(query) * np.linalg.norm(centroid) + 1e-8)
    nearest = float(np.min(np.sum((bank - query[None, :]) ** 2, axis=1)))
    return float(0.5 * cosine + 0.5 * nearest)


def score_features(features: FeatureSet, bank: RouteBank, aggregation: str = "top_1pct_mean") -> Score:
    valid = features.patch_mask
    distances = _nearest(features.patch_embeddings[valid], bank.patches)
    pscore = patch_score(distances, aggregation)
    gscore = global_distance(features.global_embedding, bank.globals)
    raw = bank.patch_weight * robust_z(pscore, bank.patch_scores) + bank.global_weight * robust_z(gscore, bank.global_scores)
    priority = float(np.clip(100.0 * (1.0 - np.exp(-max(raw, 0.0) / 3.0)), 0.0, 100.0))
    decision = "PRIORITY_REVIEW" if raw >= bank.threshold else "STANDARD_REVIEW"
    heat = distances.reshape(-1) if distances.size else np.zeros(1, dtype=np.float32)
    return Score(
        patch_score=pscore,
        global_score=gscore,
        raw_score=raw,
        priority_score=priority,
        decision=decision,
        heatmap=heat,
        rationale={"basis": "route_reference_deviation", "scope": "prioritisation_only"},
    )


def _leave_one_out(reference_features: list[FeatureSet], aggregation: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    patch_values: list[float] = []
    global_values: list[float] = []
    for index, feature in enumerate(reference_features):
        other = [x for i, x in enumerate(reference_features) if i != index]
        patches = np.concatenate([x.patch_embeddings[x.patch_mask] for x in other], axis=0)
        globals_ = np.stack([x.global_embedding for x in other])
        patch_values.append(patch_score(_nearest(feature.patch_embeddings[feature.patch_mask], patches), aggregation))
        global_values.append(global_distance(feature.global_embedding, globals_))
    patch_array, global_array = np.asarray(patch_values), np.asarray(global_values)
    raw = 0.75 * np.asarray([robust_z(x, patch_array) for x in patch_array]) + 0.25 * np.asarray(
        [robust_z(x, global_array) for x in global_array]
    )
    return patch_array, global_array, raw


def build_route_bank(route: str, reference_features: Iterable[FeatureSet], seed: int = 7) -> RouteBank:
    features = list(reference_features)
    if len(features) < 16:
        raise ValueError(f"route {route} requires at least 16 reference images")
    patch_arrays: list[np.ndarray] = []
    for feature in features:
        valid = feature.patch_embeddings[feature.patch_mask]
        if valid.shape[0] > 512:
            indexes = np.linspace(0, valid.shape[0] - 1, num=512, dtype=int)
            valid = valid[indexes]
        patch_arrays.append(valid)
    patches = np.concatenate(patch_arrays, axis=0)
    if patches.shape[0] > 50000:
        from sklearn.cluster import MiniBatchKMeans

        prototypes = min(10000, patches.shape[0])
        reducer = MiniBatchKMeans(
            n_clusters=prototypes,
            batch_size=4096,
            max_iter=50,
            n_init=1,
            random_state=seed,
            reassignment_ratio=0.0,
        )
        reducer.fit(patches)
        patches = reducer.cluster_centers_.astype(np.float32)
    globals_ = np.stack([x.global_embedding for x in features])
    p_scores, g_scores, raw_scores = _leave_one_out(features, "top_1pct_mean")
    threshold = float(np.percentile(raw_scores, 99))
    return RouteBank(route, patches, globals_, p_scores, g_scores, raw_scores, threshold)


def bundle_hash(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "sha256sums.txt"):
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_bundle(directory: Path, expected_sha256: str | None = None) -> bool:
    if not (directory / "manifest.json").is_file():
        return False
    actual = bundle_hash(directory)
    if expected_sha256 is not None and actual != expected_sha256:
        return False
    return True
