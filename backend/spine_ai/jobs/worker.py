from __future__ import annotations

import json
import logging
import os
import platform
import socket
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from spine_ai.audit.chain import append_event
from spine_ai.datasets.service import latest_label, split_leakage
from spine_ai.db.models import (
    Dataset,
    Image,
    Job,
    JobStatus,
    LabelValue,
    ModelVersion,
    Study,
)
from spine_ai.db.session import SessionLocal, init_db
from spine_ai.dicom.ingest import ingest_dataset, read_dicom
from spine_ai.ml.anomaly.scoring import RouteBank, build_route_bank, bundle_hash, score_features
from spine_ai.ml.backbones.encoder import FeatureSet, make_encoder
from spine_ai.ml.calibration.logistic import fit_calibrator, select_sensitivity_threshold
from spine_ai.ml.preprocessing.pipeline import PREPROCESS_VERSION
from spine_ai.ml.service import infer_image
from spine_ai.ml.validation.metrics import validation_metrics
from spine_ai.settings import settings
from spine_ai.storage.files import LocalStorage

logger = logging.getLogger(__name__)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _runtime_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    values = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "scikit-learn", "torch", "pydicom"):
        try:
            values[package] = version(package)
        except PackageNotFoundError:
            values[package] = "not-installed"
    return values


def claim_job(db: Session, worker_id: str) -> Job | None:
    """Claim one queued job transactionally; PostgreSQL uses SKIP LOCKED."""
    stale_before = datetime.now(UTC) - timedelta(minutes=15)
    stale_jobs = db.scalars(
        select(Job).where(Job.status == JobStatus.RUNNING, Job.locked_at < stale_before)
    ).all()
    for stale in stale_jobs:
        stale.status = JobStatus.INTERRUPTED
        stale.error_code = "WORKER_HEARTBEAT_STALE"
        stale.safe_error_message = "Worker heartbeat expired; an administrator may retry this job."
        stale.finished_at = datetime.now(UTC)
    if stale_jobs:
        db.commit()
    if db.bind and db.bind.dialect.name == "postgresql":
        row = db.execute(text("""
            SELECT id FROM jobs WHERE status = 'QUEUED'
            ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1
        """)).first()
        if not row:
            return None
        job = db.get(Job, row[0])
    else:
        job = db.execute(text("SELECT id FROM jobs WHERE status = 'QUEUED' ORDER BY created_at LIMIT 1")).first()
        job = db.get(Job, uuid.UUID(str(job[0]))) if job else None
    if not job:
        return None
    job.status = JobStatus.RUNNING
    job.locked_by = worker_id
    job.locked_at = datetime.now(UTC)
    job.started_at = datetime.now(UTC)
    db.commit()
    return job


def heartbeat(db: Session, job: Job, stage: str, completed: int, total: int) -> None:
    job.locked_at = datetime.now(UTC)
    job.progress = {
        "stage": stage,
        "completed": completed,
        "total": total,
        "percent": int(100 * completed / max(total, 1)),
    }
    db.commit()


def _feature_for_file(path: Path, encoder) -> FeatureSet:
    with np.load(path) as loaded:
        return encoder.extract(loaded["image"], loaded["mask"].astype(bool))


def build_model(db: Session, job: Job) -> ModelVersion:
    params = job.parameters
    dataset = db.get(Dataset, uuid.UUID(str(params["reference_dataset_id"])))
    if not dataset or not dataset.frozen:
        raise ValueError("reference dataset must be frozen")
    encoder = make_encoder(settings.backbone_id, settings.model_asset_manifest, settings.test_backbone)
    features_by_route: dict[str, list[FeatureSet]] = {}
    total_members = len(dataset.members)
    for member_index, member in enumerate(dataset.members, start=1):
        image = db.get(__import__("spine_ai.db.models", fromlist=["Image"]).Image, member.image_id)
        label = latest_label(db, member.image_id)
        label_value = label.label.value if label and hasattr(label.label, "value") else label.label if label else None
        if (
            not image
            or member.split != "train"
            or not image.derived_cache_path
            or label_value != LabelValue.REFERENCE_NORMAL.value
        ):
            continue
        features_by_route.setdefault(member.route, []).append(_feature_for_file(Path(image.derived_cache_path), encoder))
        if member_index % 10 == 0 or member_index == total_members:
            heartbeat(db, job, "EXTRACTING_REFERENCE_FEATURES", member_index, total_members)
    if not features_by_route:
        raise ValueError("reference dataset has no derived images")
    version = str(params.get("semantic_version", f"0.1.{str(job.id).replace('-', '')[:8]}"))
    bundle = settings.model_root / version
    if bundle.exists():
        raise ValueError("model version already exists")
    bundle.mkdir(parents=True)
    routes: dict[str, dict[str, object]] = {}
    route_banks: dict[str, RouteBank] = {}
    route_items = sorted(features_by_route.items())
    for route_index, (route, features) in enumerate(route_items, start=1):
        bank = build_route_bank(route, features, seed=7)
        route_banks[route] = bank
        bank_dir = bundle / "routes" / route
        bank.save(bank_dir)
        routes[route] = {"reference_count": len(features), "threshold": bank.threshold}
        heartbeat(db, job, "BUILDING_ROUTE_BANKS", route_index, len(route_items))
    calibration_hash: str | None = None
    calibration_dataset_id = params.get("calibration_dataset_id")
    if calibration_dataset_id:
        calibration_dataset = db.get(Dataset, uuid.UUID(str(calibration_dataset_id)))
        if not calibration_dataset or not calibration_dataset.frozen:
            raise ValueError("calibration dataset must be frozen")
        purpose = (
            calibration_dataset.purpose.value
            if hasattr(calibration_dataset.purpose, "value")
            else calibration_dataset.purpose
        )
        if purpose != "CALIBRATION":
            raise ValueError("selected calibration dataset has the wrong purpose")
        calibration_hash = calibration_dataset.manifest_hash
        calibration_by_route: dict[str, tuple[list[list[float]], list[int]]] = {}
        for member in calibration_dataset.members:
            image = db.get(Image, member.image_id)
            label = latest_label(db, member.image_id)
            if not image or not label or not image.derived_cache_path or member.route not in route_banks:
                continue
            value = label.label.value if hasattr(label.label, "value") else str(label.label)
            if value not in {LabelValue.REFERENCE_NORMAL.value, LabelValue.ABNORMAL_REVIEW.value}:
                continue
            score = score_features(
                _feature_for_file(Path(image.derived_cache_path), encoder), route_banks[member.route]
            )
            features, labels = calibration_by_route.setdefault(member.route, ([], []))
            features.append([score.raw_score, score.patch_score, score.global_score])
            labels.append(1 if value == LabelValue.ABNORMAL_REVIEW.value else 0)
        for route, (feature_rows, label_rows) in sorted(calibration_by_route.items()):
            labels_array = np.asarray(label_rows, dtype=np.int64)
            abnormal_count = int(np.sum(labels_array == 1))
            if abnormal_count < 20 or len(np.unique(labels_array)) != 2:
                routes[route]["calibration_status"] = "INSUFFICIENT_LABELLED_CASES"
                continue
            calibrator = fit_calibrator(np.asarray(feature_rows, dtype=np.float64), labels_array)
            probabilities = calibrator.predict_probability(np.asarray(feature_rows, dtype=np.float64))
            calibrator.threshold = select_sensitivity_threshold(
                labels_array, probabilities, settings.target_sensitivity
            )
            calibrator.save(bundle / "routes" / route / "calibration.json")
            routes[route].update(
                {
                    "calibration_status": "CALIBRATED",
                    "calibration_count": len(label_rows),
                    "calibration_abnormal_count": abnormal_count,
                    "threshold": calibrator.threshold,
                }
            )
    manifest = {
        "product_version": "0.1.0",
        "model_semantic_version": version,
        "created_timestamp": datetime.now(UTC).isoformat(),
        "creator": str(job.created_by) if job.created_by else "worker",
        "code_git_commit": _git_commit(),
        "runtime_versions": _runtime_versions(),
        "compute_device": os.environ.get("SPINE_DEVICE", "auto"),
        "backbone": {"name": encoder.identifier, "sha256": getattr(encoder, "asset_sha256", "test-only")},
        "backbone_licence": "Apache-2.0" if encoder.identifier == "dinov2_vits14" else "TEST_ONLY",
        "preprocessing_version": PREPROCESS_VERSION,
        "mask_version": "peripheral_mask_v1",
        "routing_version": "metadata_rules_v1",
        "route_configurations": routes,
        "reference_dataset_hash": dataset.manifest_hash,
        "calibration_dataset_hash": calibration_hash,
        "random_seed": 7,
        "feature_layer": "last",
        "coreset_ratio": "all_if_small_or_25000",
        "patch_aggregation": "top_1pct_mean",
        "calibration_algorithm": "optional_logistic_regression",
        "thresholds": {route: values["threshold"] for route, values in routes.items()},
        "intended_use": "study prioritisation for human review; not a diagnostic conclusion",
        "restrictions": ["site-local validation required", "never name a medical condition", "research status until validation gate completion"],
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (bundle / "NOTICE.txt").write_text("Standard DINOv2 use requires a separately approved Apache-2.0 asset. Synthetic test encoder is not a clinical asset.\n", encoding="utf-8")
    digest = bundle_hash(bundle)
    (bundle / "sha256sums.txt").write_text(f"{digest}  BUNDLE\n", encoding="utf-8")
    model = ModelVersion(
        semantic_version=version,
        status="DRAFT",
        model_bundle_path=str(bundle),
        model_bundle_sha256=digest,
        backbone_id=encoder.identifier,
        backbone_sha256=getattr(encoder, "asset_sha256", "test-only"),
        preprocess_version=PREPROCESS_VERSION,
        reference_dataset_hash=dataset.manifest_hash or "",
        calibration_dataset_hash=calibration_hash,
        config={"backbone": encoder.identifier, "seed": 7},
        metrics={"research_mode": True, "allow_research_lock": settings.allow_research_lock},
        thresholds=manifest["thresholds"],
        created_by=job.created_by,
    )
    db.add(model)
    db.flush()
    return model


def validate_model(db: Session, job: Job) -> tuple[ModelVersion, dict[str, object]]:
    params = job.parameters
    model = db.get(ModelVersion, uuid.UUID(str(params["model_id"])))
    dataset = db.get(Dataset, uuid.UUID(str(params["validation_dataset_id"])))
    if not model:
        raise ValueError("model version was not found")
    model_status = model.status.value if hasattr(model.status, "value") else model.status
    if model_status != "DRAFT":
        raise ValueError("only a draft model can be validated")
    if not dataset or not dataset.frozen:
        raise ValueError("validation dataset must be frozen")
    if str(dataset.purpose.value if hasattr(dataset.purpose, "value") else dataset.purpose) != "VALIDATION":
        raise ValueError("selected dataset is not a validation dataset")
    labels: list[int] = []
    scores: list[float] = []
    routes: dict[str, tuple[list[int], list[float]]] = {}
    study_classes: dict[object, int] = {}
    for member in dataset.members:
        image = db.get(Image, member.image_id)
        label = latest_label(db, member.image_id)
        if not image or not label:
            continue
        value = label.label.value if hasattr(label.label, "value") else str(label.label)
        if value not in {LabelValue.REFERENCE_NORMAL.value, LabelValue.ABNORMAL_REVIEW.value}:
            continue
        target = 1 if value == LabelValue.ABNORMAL_REVIEW.value else 0
        result = infer_image(db, image, model)
        labels.append(target)
        scores.append(result.priority_score)
        route_labels, route_scores = routes.setdefault(member.route, ([], []))
        route_labels.append(target)
        route_scores.append(result.priority_score)
        study_classes[image.study_id] = max(target, study_classes.get(image.study_id, 0))
    if not labels:
        raise ValueError("validation dataset has no confirmed review labels")
    metrics = validation_metrics(labels, scores, 50.0)
    metrics.update(
        {
            "validation_frozen": True,
            "split_leakage": split_leakage(db, dataset),
            "abnormal_validation_studies": sum(1 for value in study_classes.values() if value == 1),
            "non_abnormal_validation_studies": sum(1 for value in study_classes.values() if value == 0),
            "sample_size": len(labels),
            "threshold": 50.0,
            "allow_research_lock": settings.allow_research_lock,
            "small_sample_warning": len(study_classes) < 300,
            "performance_by_route": {
                route: validation_metrics(route_labels, route_scores, 50.0)
                for route, (route_labels, route_scores) in sorted(routes.items())
            },
        }
    )
    model.metrics = metrics
    model.validation_dataset_hash = dataset.manifest_hash
    bundle = Path(model.model_bundle_path)
    (bundle / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["validation_dataset_hash"] = dataset.manifest_hash
    manifest["validation_metrics"] = metrics
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    model.model_bundle_sha256 = bundle_hash(bundle)
    (bundle / "sha256sums.txt").write_text(
        f"{model.model_bundle_sha256}  BUNDLE\n", encoding="utf-8"
    )
    return model, metrics


def ingest_quarantined_file(db: Session, job: Job) -> dict[str, str]:
    path = Path(str(job.parameters.get("quarantine_path", ""))).resolve()
    quarantine_root = (settings.data_root / "quarantine").resolve()
    if quarantine_root not in path.parents or not path.is_file():
        raise ValueError("quarantine object is unavailable")
    raw = path.read_bytes()
    dataset = read_dicom(raw)
    store = LocalStorage(settings.data_root, settings.secret(settings.client_secret_file))
    item = ingest_dataset(dataset, raw, store, settings.derived_root)
    pseudo_study = store.pseudo_id(item.study_uid, "study")
    study = db.scalar(select(Study).where(Study.pseudo_study_id == pseudo_study))
    if not study:
        study = Study(
            pseudo_study_id=pseudo_study,
            source_ae=str(job.parameters.get("source_ae") or "DICOM_CSTORE")[:128],
        )
        db.add(study)
        db.flush()
    pseudo_instance = store.pseudo_id(item.instance_uid, "instance")
    if not db.scalar(select(Image).where(Image.pseudo_instance_id == pseudo_instance)):
        db.add(Image(study_id=study.id, pseudo_instance_id=pseudo_instance, local_original_path=str(item.stored_path), derived_cache_path=str(item.derived_path) if item.derived_path else None, modality=item.modality, route=item.route, routing_confidence=item.confidence, qc_status=item.qc_status, pixel_hash=item.pixel_hash))
    return {"study_id": pseudo_study, "route": item.route}


def run_one(db: Session, worker_id: str) -> bool:
    job = claim_job(db, worker_id)
    if not job:
        return False
    try:
        result: dict[str, object] = {}
        if job.type == "MODEL_BUILD":
            model = build_model(db, job)
            result = {"model_id": str(model.id), "version": model.semantic_version}
            append_event(db, "MODEL_BUILD_FINISHED", "ModelVersion", str(model.id), {"version": model.semantic_version}, job.created_by)
        elif job.type == "VALIDATION":
            model, metrics = validate_model(db, job)
            result = {"model_id": str(model.id), "metrics": metrics}
            append_event(
                db,
                "VALIDATION_FINISHED",
                "ModelVersion",
                str(model.id),
                {"sample_size": metrics["sample_size"]},
                job.created_by,
            )
        elif job.type == "INGESTION":
            result = ingest_quarantined_file(db, job)
            append_event(db, "DICOM_INGESTION_FINISHED", "Study", result["study_id"], {"route": result["route"]}, job.created_by)
        else:
            raise ValueError("unsupported job type")
        job.status = JobStatus.SUCCEEDED
        job.result = result
        job.finished_at = datetime.now(UTC)
        job.progress = {"percent": 100}
        db.commit()
        return True
    except Exception as exc:
        db.rollback()
        job = db.get(Job, job.id)
        if job:
            job.status = JobStatus.FAILED
            job.error_code = "JOB_FAILED"
            job.safe_error_message = str(exc)[:500]
            job.finished_at = datetime.now(UTC)
            append_event(db, f"{job.type}_FAILED", "Job", str(job.id), {"error_code": "JOB_FAILED"}, job.created_by)
            db.commit()
        logger.exception("worker job failed", extra={"context": {"error_code": "JOB_FAILED"}})
        return True


def worker_loop() -> None:
    settings.ensure_dirs()
    init_db()
    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    while True:
        try:
            with SessionLocal() as db:
                found = run_one(db, worker_id)
        except Exception:
            logger.exception("worker database connection unavailable", extra={"context": {"error_code": "WORKER_DB_UNAVAILABLE"}})
            found = False
        if not found:
            import time

            time.sleep(1)
