from __future__ import annotations

import io
import json
import logging
import tarfile
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from spine_ai.api.schemas import (
    DatasetCreate,
    HealthResponse,
    InferenceResponse,
    JobCreate,
    LabelCreate,
    LoginRequest,
    MemberCreate,
    RouteUpdate,
    SettingUpdate,
    UserCreate,
)
from spine_ai.audit.chain import append_event, verify_chain
from spine_ai.auth.security import (
    authenticate,
    csrf_value,
    get_current_user,
    require_csrf,
    require_roles,
    session_value,
)
from spine_ai.datasets.service import (
    dataset_summary,
    ensure_no_cross_purpose_leakage,
    latest_label,
    member_rows,
    validate_freeze,
)
from spine_ai.db.models import (
    AuditEvent,
    Dataset,
    DatasetMember,
    DatasetPurpose,
    Decision,
    Image,
    ImageLabel,
    InferenceResult,
    Job,
    ModelStatus,
    ModelVersion,
    Role,
    Study,
    SystemConfig,
    User,
)
from spine_ai.db.session import get_db
from spine_ai.dicom.ingest import ingest_dataset, read_dicom
from spine_ai.ml.anomaly.scoring import verify_bundle
from spine_ai.ml.routing.rules import ROUTES
from spine_ai.ml.service import infer_study
from spine_ai.ml.validation.gates import evaluate_lock_gate
from spine_ai.settings import settings
from spine_ai.storage.files import LocalStorage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")


def storage() -> LocalStorage:
    return LocalStorage(settings.data_root, settings.secret(settings.client_secret_file))


def safe_id(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="resource not found") from exc


@router.get("/health/live", response_model=HealthResponse)
def live() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/health/ready", response_model=HealthResponse)
def ready(db: Session = Depends(get_db)) -> HealthResponse:
    db.execute(select(func.count(User.id)))
    return HealthResponse(status="ready")


@router.post("/auth/login")
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)) -> JSONResponse:
    user = authenticate(payload.username, payload.password, request.client.host if request.client else "unknown")
    if not user:
        append_event(db, "LOGIN_FAILURE", "User", payload.username, {"reason": "credentials_or_rate_limit"})
        db.commit()
        raise HTTPException(status_code=401, detail="invalid credentials")
    append_event(db, "LOGIN_SUCCESS", "User", str(user.id), {"role": user.role.value if hasattr(user.role, "value") else user.role})
    db.commit()
    role = user.role.value if hasattr(user.role, "value") else user.role
    csrf = csrf_value()
    response = JSONResponse({"username": user.username, "role": role, "csrf_token": csrf})
    response.set_cookie("spine_session", session_value(user.username), httponly=True, secure=settings.csrf_secure, samesite="strict", max_age=settings.session_ttl_seconds)
    response.set_cookie("spine_csrf", csrf, httponly=False, secure=settings.csrf_secure, samesite="strict", max_age=settings.session_ttl_seconds)
    return response


@router.post("/auth/logout")
def logout(user=Depends(get_current_user), _: None = Depends(require_csrf), db: Session = Depends(get_db)) -> JSONResponse:
    append_event(db, "LOGOUT", "User", str(user.id), {})
    db.commit()
    response = JSONResponse({"status": "logged_out"})
    response.delete_cookie("spine_session", samesite="strict", secure=settings.csrf_secure)
    response.delete_cookie("spine_csrf", samesite="strict", secure=settings.csrf_secure)
    return response


@router.get("/auth/me")
def me(user=Depends(get_current_user)) -> dict[str, str]:
    return {"username": user.username, "role": user.role.value if hasattr(user.role, "value") else user.role}


@router.get("/system/status")
def system_status(db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    models = db.scalars(
        select(ModelVersion)
        .where(ModelVersion.status.in_([ModelStatus.LOCKED, ModelStatus.VALIDATED_RESEARCH]))
        .order_by(ModelVersion.created_at.desc())
    ).all()
    active = next((model for model in models if model.config.get("active", False)), None)
    return {
        "active_model_version": active.semantic_version if active else None,
        "active_model_status": (
            active.status.value if active and hasattr(active.status, "value") else active.status if active else None
        ),
        "environment": settings.app_env,
        "telemetry": False,
        "research_uploads": settings.research_uploads,
        "routes": list(ROUTES),
    }


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    today = datetime.now(UTC).date()
    studies = db.scalars(select(Study).order_by(Study.received_at.desc())).all()
    today_studies = [study for study in studies if study.received_at.date() == today]
    decisions = Counter(study.aggregate_decision or "PENDING" for study in today_studies)
    models = db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
    active = next((model for model in models if model.config.get("active", False)), None)
    validated = [model for model in models if model.validation_dataset_hash]
    route_coverage = sorted(
        {
            route
            for model in ([active] if active else [])
            for route in model.thresholds
        }
    )
    return {
        "studies_received_today": len(today_studies),
        "priority_review_count": decisions[Decision.PRIORITY_REVIEW.value],
        "standard_review_count": decisions[Decision.STANDARD_REVIEW.value],
        "unsupported_qc_count": decisions[Decision.UNSUPPORTED_QC.value],
        "pending_count": decisions["PENDING"],
        "active_model_version": active.semantic_version if active else None,
        "active_model_status": (
            active.status.value if active and hasattr(active.status, "value") else active.status if active else None
        ),
        "route_coverage": route_coverage,
        "last_validation_date": max((model.created_at for model in validated), default=None),
    }


@router.get("/studies")
def list_studies(db: Session = Depends(get_db), user=Depends(get_current_user)) -> list[dict[str, object]]:
    studies = db.scalars(select(Study).order_by(Study.received_at.desc())).all()
    return [
        {
            "id": str(study.id),
            "study_id": study.pseudo_study_id,
            "received_at": study.received_at,
            "priority_score": study.aggregate_priority_score,
            "decision": study.aggregate_decision,
            "image_count": len(study.images),
            "routes": sorted({image.route for image in study.images}),
            "qc_flag": any(image.qc_status == "UNSUPPORTED_QC" for image in study.images),
            "model_version": study.active_model_version,
            "status": study.status,
        }
        for study in studies
    ]


@router.get("/studies/{study_id}")
def study_detail(study_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    study = db.get(Study, safe_id(study_id))
    if not study:
        raise HTTPException(status_code=404, detail="study not found")
    results = db.scalars(select(InferenceResult).join(Image).where(Image.study_id == study.id)).all()
    return {
        "id": str(study.id),
        "study_id": study.pseudo_study_id,
        "received_at": study.received_at,
        "decision": study.aggregate_decision,
        "priority_score": study.aggregate_priority_score,
        "model_version": study.active_model_version,
        "images": [
            {
                "id": str(image.id),
                "route": image.route,
                "routing_confidence": image.routing_confidence,
                "qc_status": image.qc_status,
                "label": (
                    (label.label.value if hasattr(label.label, "value") else label.label)
                    if (label := latest_label(db, image.id))
                    else None
                ),
                "preview_url": f"/api/v1/images/{image.id}/preview" if image.derived_cache_path else None,
            }
            for image in study.images
        ],
        "results": [
            {
                "route": result.route,
                "priority_score": result.priority_score,
                "decision": result.decision.value if hasattr(result.decision, "value") else result.decision,
                "explanation": result.explanation,
                "created_at": result.created_at,
            }
            for result in results
        ],
    }


@router.post("/inference/study/{study_id}", response_model=InferenceResponse)
def inference_study(study_id: str, db: Session = Depends(get_db), user=Depends(get_current_user), _: None = Depends(require_csrf)) -> InferenceResponse:
    study = db.get(Study, safe_id(study_id))
    if not study:
        raise HTTPException(status_code=404, detail="study not found")
    return InferenceResponse.model_validate(infer_study(db, study))


@router.get("/images/{image_id}/preview")
def preview(image_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> FileResponse:
    image = db.get(Image, safe_id(image_id))
    if not image or not image.derived_cache_path:
        raise HTTPException(status_code=404, detail="preview unavailable")
    path = Path(image.derived_cache_path).resolve()
    if settings.derived_root.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="preview unavailable")
    import numpy as np
    from PIL import Image as PILImage

    with np.load(path) as loaded:
        pixels = (np.clip(loaded["image"], 0, 1) * 255).astype("uint8")
    preview_path = path.with_suffix(".png")
    PILImage.fromarray(pixels).save(preview_path)
    return FileResponse(preview_path, media_type="image/png")


@router.post("/images/{image_id}/labels")
def label_image(image_id: str, payload: LabelCreate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, str]:
    image = db.get(Image, safe_id(image_id))
    if not image or payload.label not in {x.value for x in __import__("spine_ai.db.models", fromlist=["LabelValue"]).LabelValue}:
        raise HTTPException(status_code=400, detail="invalid image or label")
    previous = db.scalars(select(ImageLabel).where(ImageLabel.image_id == image.id).order_by(ImageLabel.created_at.desc())).first()
    record = ImageLabel(image_id=image.id, label=payload.label, user_id=user.id, supersedes_label_id=previous.id if previous else None)
    db.add(record)
    append_event(db, "LABEL_SUPERSEDED" if previous else "LABEL_CREATED", "Image", str(image.id), {"label": payload.label}, user.id)
    db.commit()
    return {"status": "recorded", "label": payload.label}


@router.get("/images/{image_id}/labels")
def label_history(image_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> list[dict[str, object]]:
    image = db.get(Image, safe_id(image_id))
    if not image:
        raise HTTPException(status_code=404, detail="image not found")
    labels = db.scalars(
        select(ImageLabel).where(ImageLabel.image_id == image.id).order_by(ImageLabel.created_at.desc())
    ).all()
    return [
        {
            "id": str(label.id),
            "label": label.label.value if hasattr(label.label, "value") else label.label,
            "created_at": label.created_at,
            "user_id": str(label.user_id),
            "supersedes_label_id": str(label.supersedes_label_id) if label.supersedes_label_id else None,
        }
        for label in labels
    ]


@router.post("/images/{image_id}/route")
def correct_route(image_id: str, payload: RouteUpdate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, str]:
    image = db.get(Image, safe_id(image_id))
    if not image:
        raise HTTPException(status_code=404, detail="image not found")
    previous = image.route
    image.route = payload.route
    image.routing_confidence = 1.0
    image.qc_status = "ROUTED" if payload.route not in {"SPINE_OTHER", "UNSUPPORTED"} else "UNSUPPORTED_QC"
    append_event(
        db,
        "IMAGE_ROUTE_CORRECTED",
        "Image",
        str(image.id),
        {"previous_route": previous, "route": payload.route},
        user.id,
    )
    db.commit()
    return {"route": image.route, "qc_status": image.qc_status}


@router.get("/images")
def list_images(db: Session = Depends(get_db), user=Depends(get_current_user)) -> list[dict[str, object]]:
    images = db.scalars(select(Image).order_by(Image.created_at.desc())).all()
    return [
        {
            "id": str(image.id),
            "study_id": str(image.study_id),
            "pseudo_instance_id": image.pseudo_instance_id,
            "route": image.route,
            "qc_status": image.qc_status,
            "created_at": image.created_at,
            "label": (
                (label.label.value if hasattr(label.label, "value") else label.label)
                if (label := latest_label(db, image.id))
                else None
            ),
            "preview_url": f"/api/v1/images/{image.id}/preview" if image.derived_cache_path else None,
        }
        for image in images
    ]


@router.post("/datasets")
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, str]:
    if payload.purpose not in {x.value for x in DatasetPurpose}:
        raise HTTPException(status_code=400, detail="invalid dataset purpose")
    dataset = Dataset(name=payload.name, purpose=payload.purpose)
    db.add(dataset)
    append_event(db, "DATASET_CREATED", "Dataset", str(dataset.id), {"purpose": payload.purpose}, user.id)
    db.commit()
    return {"id": str(dataset.id)}


@router.post("/datasets/{dataset_id}/members")
def add_member(dataset_id: str, payload: MemberCreate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, str]:
    dataset = db.get(Dataset, safe_id(dataset_id))
    image = db.get(Image, payload.image_id)
    if not dataset or not image:
        raise HTTPException(status_code=404, detail="dataset or image not found")
    if dataset.frozen:
        raise HTTPException(status_code=409, detail="frozen dataset is immutable")
    if payload.split not in {"train", "calibration", "validation"}:
        raise HTTPException(status_code=400, detail="invalid split")
    try:
        ensure_no_cross_purpose_leakage(db, dataset, image)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if db.scalar(
        select(DatasetMember).where(
            DatasetMember.dataset_id == dataset.id, DatasetMember.image_id == image.id
        )
    ):
        raise HTTPException(status_code=409, detail="image is already a dataset member")
    member = DatasetMember(dataset_id=dataset.id, image_id=image.id, route=image.route, split=payload.split)
    db.add(member)
    append_event(db, "DATASET_MEMBER_ADDED", "Dataset", str(dataset.id), {"image_id": str(image.id), "split": payload.split}, user.id)
    db.commit()
    return {"status": "added"}


@router.post("/datasets/{dataset_id}/freeze")
def freeze_dataset(dataset_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, object]:
    import hashlib
    dataset = db.get(Dataset, safe_id(dataset_id))
    if not dataset:
        raise HTTPException(status_code=404, detail="dataset not found")
    try:
        validate_freeze(db, dataset)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    dataset.frozen = True
    dataset.frozen_at = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    payload = [{"image_id": str(m.image_id), "route": m.route, "split": m.split} for m in sorted(dataset.members, key=lambda m: str(m.image_id))]
    dataset.manifest_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    append_event(db, "DATASET_FROZEN", "Dataset", str(dataset.id), {"manifest_hash": dataset.manifest_hash}, user.id)
    db.commit()
    return {"id": str(dataset.id), "manifest_hash": dataset.manifest_hash}


@router.post("/datasets/{dataset_id}/clone")
def clone_dataset(dataset_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, str]:
    source = db.get(Dataset, safe_id(dataset_id))
    if not source or not source.frozen:
        raise HTTPException(status_code=409, detail="only frozen datasets can be cloned")
    clone = Dataset(name=f"{source.name} clone", purpose=source.purpose)
    db.add(clone)
    db.flush()
    for member in source.members:
        db.add(DatasetMember(dataset_id=clone.id, image_id=member.image_id, route=member.route, split=member.split))
    append_event(db, "DATASET_CLONED", "Dataset", str(clone.id), {"source_dataset": str(source.id)}, user.id)
    db.commit()
    return {"id": str(clone.id)}


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db), user=Depends(get_current_user)) -> list[dict[str, object]]:
    datasets = db.scalars(select(Dataset).order_by(Dataset.created_at.desc())).all()
    return [dataset_summary(db, dataset) for dataset in datasets]


@router.get("/datasets/diversity-candidates")
def diversity_candidates(route: str = Query(...), limit: int = Query(default=16, ge=1, le=64), db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.RADIOLOGIST, Role.ML_OPERATOR))) -> dict[str, object]:
    if route not in ROUTES[:-2]:
        raise HTTPException(status_code=400, detail="a supported canonical route is required")
    candidates = [
        image
        for image in db.scalars(select(Image).where(Image.route == route).order_by(Image.created_at)).all()
        if image.derived_cache_path and latest_label(db, image.id) is None
    ]
    if not candidates:
        return {"route": route, "candidates": [], "basis": "embedding_diversity_selection"}
    try:
        import numpy as np
        from sklearn.cluster import MiniBatchKMeans

        from spine_ai.ml.backbones.encoder import make_encoder

        encoder = make_encoder(settings.backbone_id, settings.model_asset_manifest, settings.test_backbone)
        embeddings: list[np.ndarray] = []
        usable: list[Image] = []
        for image in candidates:
            path = Path(image.derived_cache_path or "")
            if not path.is_file() or settings.derived_root.resolve() not in path.resolve().parents:
                continue
            with np.load(path) as loaded:
                features = encoder.extract(loaded["image"], loaded["mask"].astype(bool))
            embeddings.append(features.global_embedding)
            usable.append(image)
        if len(usable) <= limit:
            selected = usable
        else:
            values = np.stack(embeddings)
            clusters = MiniBatchKMeans(n_clusters=limit, random_state=7, n_init=5).fit(values)
            selected_indexes: set[int] = set()
            distances = clusters.transform(values)
            for cluster_index in range(limit):
                selected_indexes.add(int(np.argmin(distances[:, cluster_index])))
            selected = [usable[index] for index in sorted(selected_indexes)]
    except Exception as exc:
        raise HTTPException(status_code=409, detail="diversity selection could not run with the approved local encoder") from exc
    return {
        "route": route,
        "basis": "embedding_diversity_selection",
        "candidates": [
            {"image_id": str(image.id), "study_id": str(image.study_id), "route": image.route}
            for image in selected
        ],
    }


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    dataset = db.get(Dataset, safe_id(dataset_id))
    if not dataset:
        raise HTTPException(status_code=404, detail="dataset not found")
    result = dataset_summary(db, dataset)
    result["members"] = member_rows(db, dataset)
    return result


@router.delete("/datasets/{dataset_id}/members/{member_id}")
def remove_member(dataset_id: str, member_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> dict[str, str]:
    dataset = db.get(Dataset, safe_id(dataset_id))
    member = db.get(DatasetMember, safe_id(member_id))
    if not dataset or not member or member.dataset_id != dataset.id:
        raise HTTPException(status_code=404, detail="dataset member not found")
    if dataset.frozen:
        raise HTTPException(status_code=409, detail="frozen dataset is immutable")
    db.delete(member)
    append_event(db, "DATASET_MEMBER_REMOVED", "Dataset", str(dataset.id), {"image_id": str(member.image_id)}, user.id)
    db.commit()
    return {"status": "removed"}


@router.post("/jobs")
def create_job(payload: JobCreate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR)), _: None = Depends(require_csrf)) -> dict[str, str]:
    if payload.type not in {"MODEL_BUILD", "VALIDATION", "INGESTION"}:
        raise HTTPException(status_code=400, detail="unsupported job type")
    job = Job(type=payload.type, parameters=payload.parameters, created_by=user.id)
    db.add(job)
    db.flush()
    append_event(db, f"{payload.type}_STARTED", "Job", str(job.id), {}, user.id)
    db.commit()
    return {"id": str(job.id), "status": job.status.value}


@router.get("/jobs")
def list_jobs(db: Session = Depends(get_db), user=Depends(get_current_user)) -> list[dict[str, object]]:
    jobs = db.scalars(select(Job).order_by(Job.created_at.desc())).all()
    return [{"id": str(j.id), "type": j.type, "status": j.status.value if hasattr(j.status, "value") else j.status, "progress": j.progress, "result": j.result, "error": j.safe_error_message} for j in jobs]


@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    job = db.get(Job, safe_id(job_id))
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return {
        "id": str(job.id),
        "type": job.type,
        "status": job.status.value if hasattr(job.status, "value") else job.status,
        "parameters": job.parameters,
        "progress": job.progress,
        "result": job.result,
        "error_code": job.error_code,
        "safe_error_message": job.safe_error_message,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.ML_OPERATOR)), _: None = Depends(require_csrf)) -> dict[str, str]:
    job = db.get(Job, safe_id(job_id))
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    status_value = job.status.value if hasattr(job.status, "value") else job.status
    if status_value != "QUEUED":
        raise HTTPException(status_code=409, detail="only queued jobs can be cancelled safely")
    job.status = "CANCELLED"
    job.finished_at = datetime.now(UTC)
    append_event(db, "JOB_CANCELLED", "Job", str(job.id), {"type": job.type}, user.id)
    db.commit()
    return {"status": "CANCELLED"}


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN)), _: None = Depends(require_csrf)) -> dict[str, str]:
    source = db.get(Job, safe_id(job_id))
    if not source:
        raise HTTPException(status_code=404, detail="job not found")
    status_value = source.status.value if hasattr(source.status, "value") else source.status
    if status_value not in {"FAILED", "INTERRUPTED"}:
        raise HTTPException(status_code=409, detail="only failed or interrupted jobs can be retried")
    retry = Job(type=source.type, parameters=source.parameters, created_by=user.id)
    db.add(retry)
    db.flush()
    append_event(db, "JOB_RETRIED", "Job", str(retry.id), {"source_job_id": str(source.id)}, user.id)
    db.commit()
    return {"id": str(retry.id), "status": "QUEUED"}


@router.get("/models")
def list_models(db: Session = Depends(get_db), user=Depends(get_current_user)) -> list[dict[str, object]]:
    models = db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
    return [
        {
            "id": str(model.id),
            "version": model.semantic_version,
            "status": model.status.value if hasattr(model.status, "value") else model.status,
            "active": bool(model.config.get("active", False)),
            "backbone_id": model.backbone_id,
            "metrics": model.metrics,
            "thresholds": model.thresholds,
            "created_at": model.created_at,
        }
        for model in models
    ]


@router.get("/models/{model_id}")
def get_model(model_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    model = db.get(ModelVersion, safe_id(model_id))
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    return {
        "id": str(model.id),
        "version": model.semantic_version,
        "status": model.status.value if hasattr(model.status, "value") else model.status,
        "active": bool(model.config.get("active", False)),
        "bundle_sha256": model.model_bundle_sha256,
        "backbone_id": model.backbone_id,
        "backbone_sha256": model.backbone_sha256,
        "preprocess_version": model.preprocess_version,
        "reference_dataset_hash": model.reference_dataset_hash,
        "calibration_dataset_hash": model.calibration_dataset_hash,
        "validation_dataset_hash": model.validation_dataset_hash,
        "config": model.config,
        "metrics": model.metrics,
        "thresholds": model.thresholds,
        "created_at": model.created_at,
        "locked_at": model.locked_at,
    }


@router.get("/models/{model_id}/validation-report")
def validation_report(model_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> dict[str, object]:
    model = db.get(ModelVersion, safe_id(model_id))
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    if not model.validation_dataset_hash:
        raise HTTPException(status_code=404, detail="validation has not been completed")
    return {"model_id": str(model.id), "version": model.semantic_version, "metrics": model.metrics}


@router.post("/models/{model_id}/lock")
def lock_model(model_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN)), _: None = Depends(require_csrf)) -> dict[str, object]:
    model = db.get(ModelVersion, safe_id(model_id))
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    if not verify_chain(db):
        raise HTTPException(status_code=409, detail="audit chain verification failed")
    if not verify_bundle(Path(model.model_bundle_path), model.model_bundle_sha256):
        raise HTTPException(status_code=409, detail="model bundle integrity verification failed")
    gate = evaluate_lock_gate(
        model.metrics,
        {
            "target_sensitivity": settings.target_sensitivity,
            "min_abnormal_validation_studies": settings.lock_min_abnormal_validation,
            "min_non_abnormal_validation_studies": settings.lock_min_non_abnormal_validation,
        },
        research_override=settings.allow_research_lock,
    )
    if not gate.allowed:
        raise HTTPException(status_code=409, detail={"message": "model lock gates were not satisfied", "reasons": list(gate.reasons)})
    model.status = ModelStatus.VALIDATED_RESEARCH if gate.status == "VALIDATED_RESEARCH" else ModelStatus.LOCKED
    model.approved_by = user.id
    model.locked_at = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    append_event(db, "MODEL_LOCKED", "ModelVersion", str(model.id), {"status": model.status.value}, user.id)
    db.commit()
    return {"status": model.status.value, "research": model.status == ModelStatus.VALIDATED_RESEARCH}


@router.post("/models/{model_id}/activate")
def activate_model(model_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN)), _: None = Depends(require_csrf)) -> dict[str, str]:
    model = db.get(ModelVersion, safe_id(model_id))
    if not model or model.status not in {ModelStatus.LOCKED, ModelStatus.VALIDATED_RESEARCH}:
        raise HTTPException(status_code=409, detail="model is not lockable/active")
    if not verify_bundle(Path(model.model_bundle_path), model.model_bundle_sha256):
        raise HTTPException(status_code=409, detail="model bundle integrity verification failed")
    for current in db.scalars(select(ModelVersion)).all():
        current.config = {**current.config, "active": current.id == model.id}
    append_event(db, "MODEL_ACTIVATED", "ModelVersion", str(model.id), {"version": model.semantic_version, "research": model.status == ModelStatus.VALIDATED_RESEARCH}, user.id)
    db.commit()
    return {"version": model.semantic_version}


@router.post("/models/{model_id}/retire")
def retire_model(model_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN)), _: None = Depends(require_csrf)) -> dict[str, str]:
    model = db.get(ModelVersion, safe_id(model_id))
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    model.status = ModelStatus.RETIRED
    model.config = {**model.config, "active": False}
    append_event(db, "MODEL_RETIRED", "ModelVersion", str(model.id), {"version": model.semantic_version}, user.id)
    db.commit()
    return {"status": ModelStatus.RETIRED.value}


@router.get("/models/{model_id}/export")
def export_model(model_id: str, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.AUDITOR))) -> StreamingResponse:
    model = db.get(ModelVersion, safe_id(model_id))
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    bundle = Path(model.model_bundle_path).resolve()
    if settings.model_root.resolve() not in bundle.parents or not bundle.is_dir():
        raise HTTPException(status_code=409, detail="model bundle is unavailable")
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        archive.add(bundle, arcname=f"model-{model.semantic_version}")
    stream.seek(0)
    append_event(db, "MODEL_EXPORTED", "ModelVersion", str(model.id), {"version": model.semantic_version}, user.id)
    db.commit()
    return StreamingResponse(
        stream,
        media_type="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="model-{model.semantic_version}.tar.gz"'},
    )


@router.post("/inference/file", response_model=InferenceResponse)
async def inference_file(request: Request, file: Annotated[UploadFile, File(...)], db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.RADIOLOGIST)), _: None = Depends(require_csrf)) -> InferenceResponse:
    if not settings.research_uploads:
        raise HTTPException(status_code=403, detail="research upload is disabled")
    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="upload too large")
    try:
        dataset = read_dicom(content)
        ingested = ingest_dataset(dataset, content, storage(), settings.derived_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    pseudo_study = storage().pseudo_id(ingested.study_uid, "study")
    study = db.scalar(select(Study).where(Study.pseudo_study_id == pseudo_study))
    if not study:
        study = Study(pseudo_study_id=pseudo_study)
        db.add(study)
        db.flush()
    image = Image(study_id=study.id, pseudo_instance_id=storage().pseudo_id(ingested.instance_uid, "instance"), local_original_path=str(ingested.stored_path), derived_cache_path=str(ingested.derived_path) if ingested.derived_path else None, modality=ingested.modality, route=ingested.route, routing_confidence=ingested.confidence, qc_status=ingested.qc_status, pixel_hash=ingested.pixel_hash)
    db.add(image)
    append_event(db, "DICOM_IMPORTED", "Study", str(study.id), {"route": ingested.route, "modality": ingested.modality}, user.id)
    db.commit()
    active = db.scalar(select(ModelVersion).where(ModelVersion.status.in_([ModelStatus.LOCKED, ModelStatus.VALIDATED_RESEARCH])).order_by(ModelVersion.created_at.desc()))
    if active:
        return InferenceResponse.model_validate(infer_study(db, study))
    decision = (
        Decision.UNSUPPORTED_QC.value
        if ingested.qc_status == "UNSUPPORTED_QC"
        else Decision.PRIORITY_REVIEW.value
    )
    return InferenceResponse(
        study_id=study.pseudo_study_id,
        model_version=None,
        priority_score=100.0,
        decision=decision,
        image_results=[{"route": ingested.route, "priority_score": 100.0, "decision": decision}],
    )


@router.get("/inference/results/{study_id}", response_model=InferenceResponse)
def inference_result(study_id: str, db: Session = Depends(get_db), user=Depends(get_current_user)) -> InferenceResponse:
    study = db.get(Study, safe_id(study_id))
    if not study or study.aggregate_decision is None:
        raise HTTPException(status_code=404, detail="inference result not found")
    records = db.scalars(
        select(InferenceResult).join(Image).where(Image.study_id == study.id).order_by(InferenceResult.created_at.desc())
    ).all()
    return InferenceResponse(
        study_id=study.pseudo_study_id,
        model_version=study.active_model_version,
        priority_score=study.aggregate_priority_score or 0.0,
        decision=study.aggregate_decision,
        image_results=[
            {
                "route": record.route,
                "anomaly_score": 0.75 * record.patch_score + 0.25 * record.global_score,
                "priority_score": record.priority_score,
                "decision": record.decision.value if hasattr(record.decision, "value") else record.decision,
                "explanation": record.explanation,
            }
            for record in records
        ],
    )


@router.get("/audit")
def audit_list(event_type: str | None = Query(default=None, max_length=128), entity_type: str | None = Query(default=None, max_length=128), limit: int = Query(default=200, ge=1, le=1000), db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.AUDITOR))) -> list[dict[str, object]]:
    statement = select(AuditEvent).order_by(AuditEvent.sequence.desc()).limit(limit)
    if event_type:
        statement = statement.where(AuditEvent.event_type == event_type)
    if entity_type:
        statement = statement.where(AuditEvent.entity_type == entity_type)
    return [
        {
            "sequence": event.sequence,
            "occurred_at": event.occurred_at,
            "actor_user_id": str(event.actor_user_id) if event.actor_user_id else None,
            "event_type": event.event_type,
            "entity_type": event.entity_type,
            "entity_id": event.entity_id,
            "payload": event.payload,
            "previous_hash": event.previous_hash,
            "event_hash": event.event_hash,
        }
        for event in db.scalars(statement).all()
    ]


@router.get("/audit/verify")
def audit_verify(db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN, Role.AUDITOR))) -> dict[str, bool]:
    return {"valid": verify_chain(db)}


@router.get("/users")
def list_users(db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN))) -> list[dict[str, object]]:
    return [
        {
            "id": str(account.id),
            "username": account.username,
            "role": account.role.value if hasattr(account.role, "value") else account.role,
            "active": account.active,
            "created_at": account.created_at,
        }
        for account in db.scalars(select(User).order_by(User.username)).all()
    ]


@router.post("/users")
def create_user(payload: UserCreate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN)), _: None = Depends(require_csrf)) -> dict[str, str]:
    if db.scalar(select(User).where(User.username == payload.username)):
        raise HTTPException(status_code=409, detail="username already exists")
    from spine_ai.auth.security import hash_password

    account = User(username=payload.username, password_hash=hash_password(payload.password), role=payload.role)
    db.add(account)
    db.flush()
    append_event(db, "USER_CREATED", "User", str(account.id), {"role": payload.role}, user.id)
    db.commit()
    return {"id": str(account.id), "username": account.username}


@router.get("/settings")
def get_settings(db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN))) -> dict[str, object]:
    values: dict[str, object] = {
        "dicom_ae_title": settings.dicom_ae_title,
        "dicom_bind_port": settings.dicom_bind_port,
        "allowed_calling_ae_titles": sorted(settings.allowed_calling_aes),
        "max_upload_bytes": settings.max_upload_bytes,
        "session_ttl_seconds": settings.session_ttl_seconds,
        "route_confidence_threshold": settings.route_confidence_threshold,
        "minimum_references_per_route": settings.min_references_per_route,
        "research_uploads": settings.research_uploads,
        "research_lock_enabled": settings.allow_research_lock,
        "telemetry": False,
    }
    for record in db.scalars(select(SystemConfig)).all():
        if record.key in values:
            values[record.key] = record.value
    return values


@router.put("/settings/{key}")
def update_setting(key: str, payload: SettingUpdate, db: Session = Depends(get_db), user=Depends(require_roles(Role.ADMIN)), _: None = Depends(require_csrf)) -> dict[str, object]:
    allowed: dict[str, tuple[type, str]] = {
        "dicom_ae_title": (str, "restart_required"),
        "dicom_bind_port": (int, "restart_required"),
        "allowed_calling_ae_titles": (str, "restart_required"),
        "max_upload_bytes": (int, "applied"),
        "session_ttl_seconds": (int, "applied"),
        "route_confidence_threshold": (float, "applied"),
    }
    if key not in allowed:
        raise HTTPException(status_code=400, detail="setting is not editable through the browser")
    expected, effect = allowed[key]
    try:
        value = expected(payload.value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="setting value has the wrong type") from exc
    if key == "dicom_bind_port" and not 1 <= int(value) <= 65535:
        raise HTTPException(status_code=400, detail="DICOM port is outside the valid range")
    if key in {"max_upload_bytes", "session_ttl_seconds"} and int(value) <= 0:
        raise HTTPException(status_code=400, detail="setting must be positive")
    if key == "route_confidence_threshold" and not 0.0 <= float(value) <= 1.0:
        raise HTTPException(status_code=400, detail="routing threshold must be between zero and one")
    record = db.get(SystemConfig, key)
    if record:
        record.value = value
        record.updated_by = user.id
    else:
        db.add(SystemConfig(key=key, value=value, updated_by=user.id))
    if effect == "applied":
        setattr(settings, key, value)
    append_event(db, "CONFIGURATION_CHANGED", "SystemConfig", key, {"effect": effect}, user.id)
    db.commit()
    return {"key": key, "value": value, "effect": effect}
