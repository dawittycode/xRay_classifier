from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from spine_ai.db.models import Dataset, DatasetMember, DatasetPurpose, Image, ImageLabel, LabelValue


def latest_label(db: Session, image_id: object) -> ImageLabel | None:
    return db.scalar(
        select(ImageLabel)
        .where(ImageLabel.image_id == image_id)
        .order_by(ImageLabel.created_at.desc(), ImageLabel.id.desc())
        .limit(1)
    )


def readiness_level(count: int) -> str:
    if count < 16:
        return "INSUFFICIENT"
    if count < 64:
        return "EXPERIMENTAL_MINIMAL"
    if count < 200:
        return "PREFERRED_PILOT"
    return "STRONGER_LOCAL_COVERAGE"


def dataset_summary(db: Session, dataset: Dataset) -> dict[str, Any]:
    route_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    reference_by_route: Counter[str] = Counter()
    for member in dataset.members:
        route_counts[member.route] += 1
        split_counts[member.split] += 1
        label = latest_label(db, member.image_id)
        if label:
            value = label.label.value if hasattr(label.label, "value") else str(label.label)
            label_counts[value] += 1
            if value == LabelValue.REFERENCE_NORMAL.value:
                reference_by_route[member.route] += 1
    readiness = {
        route: {"reference_count": count, "level": readiness_level(count)}
        for route, count in sorted(reference_by_route.items())
    }
    return {
        "id": str(dataset.id),
        "name": dataset.name,
        "purpose": dataset.purpose.value if hasattr(dataset.purpose, "value") else dataset.purpose,
        "frozen": dataset.frozen,
        "frozen_at": dataset.frozen_at,
        "member_count": len(dataset.members),
        "manifest_hash": dataset.manifest_hash,
        "counts": {
            "routes": dict(sorted(route_counts.items())),
            "labels": dict(sorted(label_counts.items())),
            "splits": dict(sorted(split_counts.items())),
        },
        "readiness": readiness,
    }


def member_rows(db: Session, dataset: Dataset) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for member in sorted(dataset.members, key=lambda item: str(item.id)):
        image = db.get(Image, member.image_id)
        if not image:
            continue
        label = latest_label(db, image.id)
        rows.append(
            {
                "id": str(member.id),
                "image_id": str(image.id),
                "study_id": str(image.study_id),
                "route": member.route,
                "split": member.split,
                "label": (
                    label.label.value if label and hasattr(label.label, "value") else label.label if label else None
                ),
                "qc_status": image.qc_status,
            }
        )
    return rows


def validate_freeze(db: Session, dataset: Dataset) -> None:
    if dataset.frozen:
        raise ValueError("dataset is already frozen")
    if not dataset.members:
        raise ValueError("dataset cannot be frozen without members")
    purpose = dataset.purpose.value if hasattr(dataset.purpose, "value") else dataset.purpose
    for member in dataset.members:
        label = latest_label(db, member.image_id)
        value = label.label.value if label and hasattr(label.label, "value") else label.label if label else None
        if purpose == DatasetPurpose.REFERENCE_TRAIN.value and value != LabelValue.REFERENCE_NORMAL.value:
            raise ValueError("every reference member requires a current REFERENCE_NORMAL label")
        if purpose in {DatasetPurpose.CALIBRATION.value, DatasetPurpose.VALIDATION.value} and value not in {
            LabelValue.REFERENCE_NORMAL.value,
            LabelValue.ABNORMAL_REVIEW.value,
        }:
            raise ValueError("calibration and validation members require a confirmed review label")


def split_leakage(db: Session, dataset: Dataset) -> bool:
    studies: dict[object, set[str]] = defaultdict(set)
    for member in dataset.members:
        image = db.get(Image, member.image_id)
        if image:
            studies[image.study_id].add(member.split)
    return any(len(splits) > 1 for splits in studies.values())


def ensure_no_cross_purpose_leakage(db: Session, dataset: Dataset, image: Image) -> None:
    dataset_purpose = dataset.purpose.value if hasattr(dataset.purpose, "value") else dataset.purpose
    memberships = db.scalars(select(DatasetMember).join(Dataset).join(Image)).all()
    for existing in memberships:
        existing_image = db.get(Image, existing.image_id)
        existing_dataset = db.get(Dataset, existing.dataset_id)
        if not existing_image or not existing_dataset or existing_image.study_id != image.study_id:
            continue
        other_purpose = (
            existing_dataset.purpose.value
            if hasattr(existing_dataset.purpose, "value")
            else existing_dataset.purpose
        )
        protected = {DatasetPurpose.REFERENCE_TRAIN.value, DatasetPurpose.CALIBRATION.value}
        if (dataset_purpose == DatasetPurpose.VALIDATION.value and other_purpose in protected) or (
            other_purpose == DatasetPurpose.VALIDATION.value and dataset_purpose in protected
        ):
            raise ValueError("study leakage between validation and model-construction datasets is not allowed")
