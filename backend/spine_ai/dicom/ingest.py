from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pydicom
from pydicom.dataset import Dataset, FileDataset

from spine_ai.ml.preprocessing.pipeline import preprocess_dataset
from spine_ai.ml.routing.rules import route_dataset
from spine_ai.storage.files import LocalStorage

logger = logging.getLogger(__name__)
SUPPORTED_MODALITIES = {"DX", "CR"}


@dataclass(frozen=True)
class IngestedDicom:
    study_uid: str
    series_uid: str
    instance_uid: str
    modality: str
    route: str
    confidence: float
    qc_status: str
    stored_path: Path
    pixel_hash: str
    derived_path: Path | None


def read_dicom(source: bytes | Path) -> FileDataset:
    try:
        if isinstance(source, Path):
            dataset = pydicom.dcmread(source, force=False)
        else:
            from io import BytesIO

            dataset = pydicom.dcmread(BytesIO(source), force=False)
    except Exception as exc:
        raise ValueError("DICOM could not be decoded") from exc
    if not getattr(dataset, "SOPInstanceUID", None) or not getattr(dataset, "StudyInstanceUID", None):
        raise ValueError("DICOM identifiers are missing")
    return dataset


def ingest_dataset(dataset: Dataset, raw_bytes: bytes, storage: LocalStorage, derived_root: Path) -> IngestedDicom:
    modality = str(getattr(dataset, "Modality", "")).upper()
    if modality not in SUPPORTED_MODALITIES:
        raise ValueError("unsupported modality")
    study_uid = str(dataset.StudyInstanceUID)
    series_uid = str(getattr(dataset, "SeriesInstanceUID", study_uid))
    instance_uid = str(dataset.SOPInstanceUID)
    pseudo_instance = storage.pseudo_id(instance_uid, "instance")
    stored = storage.write_bytes(pseudo_instance, raw_bytes)
    route_result = route_dataset(dataset)
    qc_status = "ROUTED" if route_result.confidence >= 0.7 and route_result.route != "UNSUPPORTED" else "UNSUPPORTED_QC"
    derived_path: Path | None = None
    pixel_hash = hashlib.sha256(raw_bytes).hexdigest()
    try:
        processed = preprocess_dataset(dataset)
        derived_path = (derived_root / pseudo_instance[:2] / f"{pseudo_instance}.npz").resolve()
        if derived_root.resolve() not in derived_path.parents:
            raise ValueError("derived path escapes configured root")
        derived_path.parent.mkdir(parents=True, exist_ok=True)
        import numpy as np

        np.savez_compressed(derived_path, image=processed.image, mask=processed.mask, route=route_result.route)
        if processed.qc.hard_failure:
            qc_status = "UNSUPPORTED_QC"
    except Exception:
        logger.warning("DICOM preprocessing failed", extra={"context": {"error_code": "PREPROCESS_FAILED"}})
        qc_status = "UNSUPPORTED_QC"
    return IngestedDicom(
        study_uid=study_uid,
        series_uid=series_uid,
        instance_uid=instance_uid,
        modality=modality,
        route=route_result.route,
        confidence=route_result.confidence,
        qc_status=qc_status,
        stored_path=stored,
        pixel_hash=pixel_hash,
        derived_path=derived_path,
    )


def dataset_metadata(dataset: Dataset) -> dict[str, Any]:
    return {
        "modality": str(getattr(dataset, "Modality", "")),
        "rows": int(getattr(dataset, "Rows", 0)),
        "columns": int(getattr(dataset, "Columns", 0)),
        "route": route_dataset(dataset).route,
    }
