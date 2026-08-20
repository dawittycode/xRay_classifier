from __future__ import annotations

from pathlib import Path

from pydicom import dcmread
from spine_ai.dicom.ingest import ingest_dataset
from spine_ai.logging_config import redact
from spine_ai.storage.files import LocalStorage


def test_ingest_does_not_copy_phi_into_derived_cache(workspace: Path) -> None:
    raw_path = Path("fixtures/synthetic/phi_isolation_fixture.dcm")
    raw = raw_path.read_bytes()
    dataset = dcmread(raw_path)
    store = LocalStorage(workspace / "original", b"client-secret")
    result = ingest_dataset(dataset, raw, store, workspace / "derived")
    assert result.stored_path != raw_path
    assert "1." not in result.stored_path.name
    assert result.derived_path is not None
    assert b"PHI_TEST" not in result.derived_path.read_bytes()
    assert "PHI_TEST" not in result.stored_path.name


def test_redaction_removes_phi_keys_and_uids() -> None:
    value = redact({"PatientName": "PHI_TEST^NEVER_STORE", "PatientID": "PID-SECRET-123", "uid": "1.2.840.123.4"})
    assert "PHI_TEST" not in str(value)
    assert "PID-SECRET" not in str(value)
    assert "1.2.840" not in str(value)
