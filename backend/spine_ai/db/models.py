from __future__ import annotations

import enum
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from spine_ai.db.session import Base


def utcnow() -> datetime:
    return datetime.now(UTC)


class Role(str, enum.Enum):
    ADMIN = "ADMIN"
    RADIOLOGIST = "RADIOLOGIST"
    ML_OPERATOR = "ML_OPERATOR"
    AUDITOR = "AUDITOR"


class DatasetPurpose(str, enum.Enum):
    REFERENCE_TRAIN = "REFERENCE_TRAIN"
    CALIBRATION = "CALIBRATION"
    VALIDATION = "VALIDATION"
    PUBLIC_BOOTSTRAP = "PUBLIC_BOOTSTRAP"


class LabelValue(str, enum.Enum):
    REFERENCE_NORMAL = "REFERENCE_NORMAL"
    ABNORMAL_REVIEW = "ABNORMAL_REVIEW"
    UNSURE = "UNSURE"
    EXCLUDE = "EXCLUDE"


class JobStatus(str, enum.Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    CANCELLED = "CANCELLED"


class ModelStatus(str, enum.Enum):
    DRAFT = "DRAFT"
    VALIDATED_RESEARCH = "VALIDATED_RESEARCH"
    LOCKED = "LOCKED"
    RETIRED = "RETIRED"


class Decision(str, enum.Enum):
    PRIORITY_REVIEW = "PRIORITY_REVIEW"
    STANDARD_REVIEW = "STANDARD_REVIEW"
    UNSUPPORTED_QC = "UNSUPPORTED_QC"


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    password_hash: Mapped[str | None] = mapped_column(String(512), nullable=True)
    role: Mapped[Role] = mapped_column(String(32), default=Role.RADIOLOGIST)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Study(Base):
    __tablename__ = "studies"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    pseudo_study_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    source_ae: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="RECEIVED")
    aggregate_priority_score: Mapped[float | None] = mapped_column(nullable=True)
    aggregate_decision: Mapped[str | None] = mapped_column(String(32), nullable=True)
    active_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    images: Mapped[list[Image]] = relationship(back_populates="study", cascade="all, delete-orphan")


class Image(Base):
    __tablename__ = "images"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    study_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("studies.id"), index=True)
    pseudo_instance_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    local_original_path: Mapped[str] = mapped_column(Text)
    derived_cache_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    modality: Mapped[str] = mapped_column(String(16))
    route: Mapped[str] = mapped_column(String(64))
    routing_confidence: Mapped[float] = mapped_column(default=0.0)
    qc_status: Mapped[str] = mapped_column(String(32), default="PENDING")
    pixel_hash: Mapped[str] = mapped_column(String(64))
    preprocess_version: Mapped[str] = mapped_column(String(64), default="spine_preprocess_v1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    study: Mapped[Study] = relationship(back_populates="images")
    labels: Mapped[list[ImageLabel]] = relationship(back_populates="image", cascade="all, delete-orphan")


class ImageLabel(Base):
    __tablename__ = "image_labels"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    image_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("images.id"), index=True)
    label: Mapped[LabelValue] = mapped_column(String(32))
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    supersedes_label_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("image_labels.id"), nullable=True)
    image: Mapped[Image] = relationship(back_populates="labels", foreign_keys=[image_id])


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200))
    purpose: Mapped[DatasetPurpose] = mapped_column(String(32))
    frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    frozen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    manifest_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    members: Mapped[list[DatasetMember]] = relationship(back_populates="dataset", cascade="all, delete-orphan")


class DatasetMember(Base):
    __tablename__ = "dataset_members"
    __table_args__ = (UniqueConstraint("dataset_id", "image_id", name="uq_dataset_image"),)
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id"), index=True)
    image_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("images.id"), index=True)
    route: Mapped[str] = mapped_column(String(64))
    split: Mapped[str] = mapped_column(String(32))
    dataset: Mapped[Dataset] = relationship(back_populates="members")


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    type: Mapped[str] = mapped_column(String(64))
    status: Mapped[JobStatus] = mapped_column(String(32), default=JobStatus.QUEUED, index=True)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    progress: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    locked_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    safe_error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    semantic_version: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[ModelStatus] = mapped_column(String(32), default=ModelStatus.DRAFT)
    model_bundle_path: Mapped[str] = mapped_column(Text)
    model_bundle_sha256: Mapped[str] = mapped_column(String(64))
    backbone_id: Mapped[str] = mapped_column(String(128))
    backbone_sha256: Mapped[str] = mapped_column(String(64))
    preprocess_version: Mapped[str] = mapped_column(String(64))
    reference_dataset_hash: Mapped[str] = mapped_column(String(64))
    calibration_dataset_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    validation_dataset_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    thresholds: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    approved_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class InferenceResult(Base):
    __tablename__ = "inference_results"
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    image_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("images.id"), index=True)
    model_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_versions.id"))
    route: Mapped[str] = mapped_column(String(64))
    patch_score: Mapped[float] = mapped_column(default=0.0)
    global_score: Mapped[float] = mapped_column(default=0.0)
    calibrated_probability: Mapped[float | None] = mapped_column(nullable=True)
    priority_score: Mapped[float] = mapped_column(default=100.0)
    decision: Mapped[Decision] = mapped_column(String(32))
    explanation: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    sequence: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    event_type: Mapped[str] = mapped_column(String(128))
    entity_type: Mapped[str] = mapped_column(String(128))
    entity_id: Mapped[str] = mapped_column(String(128))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    previous_hash: Mapped[str] = mapped_column(String(64), default="0" * 64)
    event_hash: Mapped[str] = mapped_column(String(64), unique=True)


class SystemConfig(Base):
    __tablename__ = "system_config"
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[Any] = mapped_column(JSON)
    updated_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
