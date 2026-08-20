from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from spine_ai.db.models import Decision, Image, InferenceResult, ModelStatus, ModelVersion, Study
from spine_ai.ml.anomaly.scoring import RouteBank, Score, score_features, verify_bundle
from spine_ai.ml.backbones.encoder import make_encoder
from spine_ai.ml.calibration.logistic import ScoreCalibrator
from spine_ai.settings import settings


@dataclass(frozen=True)
class SafeInference:
    score: Score | None
    decision: str
    priority_score: float
    model_version: str | None
    explanation: dict[str, str]


def aggregate_decision(priority_scores: list[float], unsupported_count: int) -> tuple[float, str]:
    maximum = max(priority_scores, default=0.0)
    if unsupported_count:
        return maximum, Decision.UNSUPPORTED_QC.value
    return maximum, Decision.PRIORITY_REVIEW.value if maximum >= 50 else Decision.STANDARD_REVIEW.value


def active_model(db: Session) -> ModelVersion | None:
    candidates = db.scalars(
        select(ModelVersion)
        .where(ModelVersion.status.in_([ModelStatus.LOCKED, ModelStatus.VALIDATED_RESEARCH]))
        .order_by(ModelVersion.created_at.desc())
    ).all()
    return next((model for model in candidates if model.config.get("active", False)), None)


def infer_image(db: Session, image: Image, model: ModelVersion | None = None) -> SafeInference:
    selected = model or active_model(db)
    if image.qc_status == "UNSUPPORTED_QC" or image.route in {"UNSUPPORTED", "SPINE_OTHER"}:
        return SafeInference(None, Decision.UNSUPPORTED_QC.value, 100.0, selected.semantic_version if selected else None, {"basis": "quality_or_route_gate", "scope": "priority_review_required"})
    if not selected or not verify_bundle(Path(selected.model_bundle_path), selected.model_bundle_sha256):
        return SafeInference(None, Decision.UNSUPPORTED_QC.value, 100.0, selected.semantic_version if selected else None, {"basis": "model_integrity_gate", "scope": "priority_review_required"})
    route_dir = Path(selected.model_bundle_path) / "routes" / image.route
    if not route_dir.is_dir():
        return SafeInference(None, Decision.UNSUPPORTED_QC.value, 100.0, selected.semantic_version, {"basis": "route_bank_missing", "scope": "priority_review_required"})
    if not image.derived_cache_path:
        return SafeInference(None, Decision.UNSUPPORTED_QC.value, 100.0, selected.semantic_version, {"basis": "derived_image_missing", "scope": "priority_review_required"})
    try:
        encoder = make_encoder(selected.backbone_id, settings.model_asset_manifest, settings.test_backbone)
        with np.load(image.derived_cache_path) as loaded:
            features = encoder.extract(loaded["image"], loaded["mask"].astype(bool))
        score = score_features(features, RouteBank.load(route_dir))
        calibration_path = route_dir / "calibration.json"
        if calibration_path.is_file():
            calibrator = ScoreCalibrator.load(calibration_path)
            probability = float(
                calibrator.predict_probability(
                    np.asarray([[score.raw_score, score.patch_score, score.global_score]])
                )[0]
            )
            score = Score(
                patch_score=score.patch_score,
                global_score=score.global_score,
                raw_score=score.raw_score,
                priority_score=100.0 * probability,
                decision=(
                    Decision.PRIORITY_REVIEW.value
                    if probability >= calibrator.threshold
                    else Decision.STANDARD_REVIEW.value
                ),
                heatmap=score.heatmap,
                rationale={"basis": "calibrated_route_reference_deviation", "scope": "prioritisation_only"},
            )
        return SafeInference(score, score.decision, score.priority_score, selected.semantic_version, score.rationale)
    except Exception:
        return SafeInference(None, Decision.UNSUPPORTED_QC.value, 100.0, selected.semantic_version, {"basis": "feature_or_scoring_failure", "scope": "priority_review_required"})


def infer_study(db: Session, study: Study) -> dict[str, object]:
    model = active_model(db)
    results: list[dict[str, object]] = []
    unsupported = 0
    scores: list[float] = []
    for image in study.images:
        result = infer_image(db, image, model)
        if result.decision == Decision.UNSUPPORTED_QC.value:
            unsupported += 1
        scores.append(result.priority_score)
        if model:
            db.add(InferenceResult(image_id=image.id, model_version_id=model.id, route=image.route, patch_score=result.score.patch_score if result.score else 0.0, global_score=result.score.global_score if result.score else 0.0, calibrated_probability=(result.priority_score / 100.0 if result.explanation.get("basis") == "calibrated_route_reference_deviation" else None), priority_score=result.priority_score, decision=result.decision, explanation=result.explanation))
        results.append({"route": image.route, "anomaly_score": result.score.raw_score if result.score else None, "priority_score": result.priority_score, "decision": result.decision, "explanation": result.explanation})
    maximum, decision = aggregate_decision(scores, unsupported)
    study.aggregate_priority_score = maximum
    study.aggregate_decision = decision
    study.active_model_version = model.semantic_version if model else None
    db.commit()
    return {"study_id": study.pseudo_study_id, "model_version": model.semantic_version if model else None, "priority_score": maximum, "decision": decision, "image_results": results}
