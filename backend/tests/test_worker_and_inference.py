from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from spine_ai.db.models import (
    Dataset,
    DatasetMember,
    Image,
    ImageLabel,
    Job,
    JobStatus,
    Study,
    User,
)
from spine_ai.db.session import SessionLocal
from spine_ai.jobs.worker import run_one
from spine_ai.ml.service import infer_image, infer_study
from spine_ai.settings import settings


@pytest.mark.integration
def test_cpu_model_build_and_safe_study_aggregation(workspace: Path) -> None:
    derived = workspace / "derived"
    model_root = workspace / "models"
    derived.mkdir(parents=True)
    model_root.mkdir(parents=True)
    settings.test_backbone = "tiny"
    with SessionLocal() as db:
        user = User(username="operator", password_hash="hash", role="ML_OPERATOR")
        db.add(user)
        study = Study(pseudo_study_id="study-pseudo")
        db.add(study)
        db.flush()
        dataset = Dataset(name="reference", purpose="REFERENCE_TRAIN", frozen=True, manifest_hash="dataset-hash")
        db.add(dataset)
        db.flush()
        for index in range(16):
            path = derived / f"{index:02d}.npz"
            image = np.zeros((64, 64), dtype=np.float32)
            image[:, 30:34] = 0.5 + index / 1000
            mask = np.ones_like(image, dtype=bool)
            np.savez_compressed(path, image=image, mask=mask)
            item = Image(study_id=study.id, pseudo_instance_id=f"{index:064x}", local_original_path=f"/data/{index}", derived_cache_path=str(path), modality="DX", route="LUMBAR_AP", routing_confidence=0.99, qc_status="ROUTED", pixel_hash=f"{index:064x}")
            db.add(item)
            db.flush()
            db.add(ImageLabel(image_id=item.id, label="REFERENCE_NORMAL", user_id=user.id))
            db.add(DatasetMember(dataset_id=dataset.id, image_id=item.id, route="LUMBAR_AP", split="train"))
        job = Job(type="MODEL_BUILD", parameters={"reference_dataset_id": str(dataset.id)}, created_by=user.id)
        db.add(job)
        db.commit()
        assert run_one(db, "test-worker")
        built = db.query(Job).filter(Job.id == job.id).one()
        assert built.status == JobStatus.SUCCEEDED
        model_id = built.result["model_id"]
        model = db.get(__import__("spine_ai.db.models", fromlist=["ModelVersion"]).ModelVersion, UUID(str(model_id)))
        assert model is not None
        assert Path(model.model_bundle_path, "manifest.json").is_file()
        supported = db.query(Image).filter(Image.study_id == study.id).first()
        assert supported is not None
        safe = infer_image(db, supported, model)
        assert safe.decision in {"PRIORITY_REVIEW", "STANDARD_REVIEW", "UNSUPPORTED_QC"}
        supported.qc_status = "UNSUPPORTED_QC"
        result = infer_study(db, study)
        assert result["decision"] == "UNSUPPORTED_QC"


def test_bundle_integrity_failure_is_unsupported(workspace: Path) -> None:
    from spine_ai.ml.anomaly.scoring import verify_bundle

    path = workspace / "bundle"
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    expected = "0" * 64
    assert not verify_bundle(path, expected)
