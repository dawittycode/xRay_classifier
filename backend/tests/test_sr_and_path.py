from __future__ import annotations

from pathlib import Path

import pytest
from spine_ai.dicom.sr import create_prioritisation_sr
from spine_ai.storage.files import LocalStorage


def test_sr_adapter_contains_only_workflow_values(tmp_path: Path) -> None:
    output = create_prioritisation_sr("0.1.0", 88.2, "PRIORITY_REVIEW", tmp_path / "result.dcm")
    assert output.is_file()
    assert b"PRIORITY_REVIEW" in output.read_bytes()


def test_path_traversal_is_rejected(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path, b"secret")
    with pytest.raises(ValueError):
        store.token_path("../outside")
