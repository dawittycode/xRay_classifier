from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    purpose: Literal["REFERENCE_TRAIN", "CALIBRATION", "VALIDATION", "PUBLIC_BOOTSTRAP"]


class MemberCreate(BaseModel):
    image_id: UUID
    split: Literal["train", "calibration", "validation"] = "train"


class LabelCreate(BaseModel):
    label: Literal["REFERENCE_NORMAL", "ABNORMAL_REVIEW", "UNSURE", "EXCLUDE"]


class RouteUpdate(BaseModel):
    route: Literal[
        "CERVICAL_AP",
        "CERVICAL_LATERAL",
        "THORACIC_AP",
        "THORACIC_LATERAL",
        "LUMBAR_AP",
        "LUMBAR_LATERAL",
        "SPINE_OTHER",
        "UNSUPPORTED",
    ]


class JobCreate(BaseModel):
    type: Literal["MODEL_BUILD", "VALIDATION", "INGESTION"]
    parameters: dict[str, Any] = Field(default_factory=dict)


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=12, max_length=256)
    role: Literal["ADMIN", "RADIOLOGIST", "ML_OPERATOR", "AUDITOR"]


class SettingUpdate(BaseModel):
    value: str | int | float | bool


class InferenceResponse(BaseModel):
    study_id: str
    model_version: str | None
    priority_score: float
    decision: str
    image_results: list[dict[str, Any]]


class UserResponse(BaseModel):
    username: str
    role: str


class HealthResponse(BaseModel):
    status: str
