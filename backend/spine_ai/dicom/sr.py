from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def create_prioritisation_sr(model_version: str, priority_score: float, decision: str, output: Path) -> Path:
    """Create a DICOM SR-compatible numeric workflow object without a finding."""
    if decision not in {"PRIORITY_REVIEW", "STANDARD_REVIEW", "UNSUPPORTED_QC"}:
        raise ValueError("invalid prioritisation decision")
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(output), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "SR"
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.ContentDate = datetime.now(UTC).strftime("%Y%m%d")
    ds.ContentTime = datetime.now(UTC).strftime("%H%M%S")
    ds.ValueType = "CONTAINER"
    ds.ConceptNameCodeSequence = Sequence([_code("Workflow prioritisation result", "99SPINE", "PRIORITY")])
    ds.ContentSequence = Sequence([
        _text_item("Model version", model_version),
        _text_item("Decision", decision),
        _num_item("Priority score", priority_score),
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(output, enforce_file_format=True)
    return output


def _code(meaning: str, scheme: str, value: str) -> Dataset:
    item = Dataset()
    item.CodeMeaning = meaning
    item.CodingSchemeDesignator = scheme
    item.CodeValue = value
    return item


def _text_item(name: str, value: str) -> Dataset:
    item = Dataset()
    item.ValueType = "TEXT"
    item.ConceptNameCodeSequence = Sequence([_code(name, "99SPINE", name.upper().replace(" ", "_")[:16])])
    item.TextValue = value
    return item


def _num_item(name: str, value: float) -> Dataset:
    item = Dataset()
    item.ValueType = "NUM"
    item.ConceptNameCodeSequence = Sequence([_code(name, "99SPINE", name.upper().replace(" ", "_")[:16])])
    item.MeasuredValueSequence = Sequence([Dataset()])
    item.MeasuredValueSequence[0].NumericValue = f"{value:.4f}"
    item.MeasuredValueSequence[0].MeasurementUnitsCodeSequence = Sequence([_code("score", "99SPINE", "SCORE")])
    return item
