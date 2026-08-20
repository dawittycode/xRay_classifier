from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from spine_ai.db.session import SessionLocal
from spine_ai.jobs.worker import run_one
from spine_ai.main import app
from spine_ai.settings import settings


def _post(client: TestClient, csrf: str, path: str, json: dict | None = None):
    return client.post(path, json=json, headers={"X-CSRF-Token": csrf})


def _upload(client: TestClient, csrf: str, path: Path):
    with path.open("rb") as handle:
        return client.post(
            "/api/v1/inference/file",
            files={"file": (path.name, handle, "application/dicom")},
            headers={"X-CSRF-Token": csrf},
        )


@pytest.mark.integration
def test_end_to_end_governed_research_workflow(workspace: Path) -> None:
    settings.research_uploads = True
    settings.allow_research_lock = True
    settings.csrf_secure = False
    settings.test_backbone = "tiny"
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin"})
        assert login.status_code == 200
        csrf = login.cookies.get("spine_csrf")
        assert csrf

        reference_images: list[str] = []
        for path in sorted(Path("fixtures/synthetic").glob("cervical_ap_*.dcm"))[:16]:
            assert _upload(client, csrf, path).status_code == 200
        for study in client.get("/api/v1/studies").json():
            detail = client.get(f"/api/v1/studies/{study['id']}").json()
            for image in detail["images"]:
                if image["route"] == "CERVICAL_AP":
                    reference_images.append(image["id"])
        assert len(reference_images) >= 16
        reference_images = reference_images[:16]
        for image_id in reference_images:
            assert _post(
                client,
                csrf,
                f"/api/v1/images/{image_id}/labels",
                {"label": "REFERENCE_NORMAL"},
            ).status_code == 200

        created = _post(
            client,
            csrf,
            "/api/v1/datasets",
            {"name": "Reference acceptance", "purpose": "REFERENCE_TRAIN"},
        )
        reference_dataset_id = created.json()["id"]
        for image_id in reference_images:
            response = _post(
                client,
                csrf,
                f"/api/v1/datasets/{reference_dataset_id}/members",
                {"image_id": image_id, "split": "train"},
            )
            assert response.status_code == 200, response.text
        frozen = _post(client, csrf, f"/api/v1/datasets/{reference_dataset_id}/freeze")
        assert frozen.status_code == 200

        build = _post(
            client,
            csrf,
            "/api/v1/jobs",
            {
                "type": "MODEL_BUILD",
                "parameters": {
                    "reference_dataset_id": reference_dataset_id,
                    "semantic_version": "0.1.0-acceptance",
                },
            },
        )
        assert build.status_code == 200
        with SessionLocal() as db:
            assert run_one(db, "acceptance-worker")
        build_result = client.get(f"/api/v1/jobs/{build.json()['id']}").json()
        assert build_result["status"] == "SUCCEEDED"
        model_id = build_result["result"]["model_id"]

        validation_image_ids: list[str] = []
        for fixture, label in [
            (Path("fixtures/synthetic/thoracic_ap_000.dcm"), "REFERENCE_NORMAL"),
            (Path("fixtures/synthetic/lumbar_lateral_perturbed.dcm"), "ABNORMAL_REVIEW"),
        ]:
            uploaded = _upload(client, csrf, fixture)
            assert uploaded.status_code == 200
            study = next(
                item
                for item in client.get("/api/v1/studies").json()
                if item["study_id"] == uploaded.json()["study_id"]
            )
            image_id = client.get(f"/api/v1/studies/{study['id']}").json()["images"][0]["id"]
            validation_image_ids.append(image_id)
            assert _post(
                client, csrf, f"/api/v1/images/{image_id}/labels", {"label": label}
            ).status_code == 200

        validation = _post(
            client,
            csrf,
            "/api/v1/datasets",
            {"name": "Validation acceptance", "purpose": "VALIDATION"},
        )
        validation_dataset_id = validation.json()["id"]
        for image_id in validation_image_ids:
            assert _post(
                client,
                csrf,
                f"/api/v1/datasets/{validation_dataset_id}/members",
                {"image_id": image_id, "split": "validation"},
            ).status_code == 200
        assert _post(client, csrf, f"/api/v1/datasets/{validation_dataset_id}/freeze").status_code == 200

        validation_job = _post(
            client,
            csrf,
            "/api/v1/jobs",
            {
                "type": "VALIDATION",
                "parameters": {"model_id": model_id, "validation_dataset_id": validation_dataset_id},
            },
        )
        with SessionLocal() as db:
            assert run_one(db, "acceptance-worker")
        validation_result = client.get(f"/api/v1/jobs/{validation_job.json()['id']}").json()
        assert validation_result["status"] == "SUCCEEDED"
        assert validation_result["result"]["metrics"]["sample_size"] == 2

        locked = _post(client, csrf, f"/api/v1/models/{model_id}/lock")
        assert locked.status_code == 200
        assert locked.json() == {"status": "VALIDATED_RESEARCH", "research": True}
        assert _post(client, csrf, f"/api/v1/models/{model_id}/activate").status_code == 200
        assert client.get("/api/v1/system/status").json()["active_model_version"] == "0.1.0-acceptance"
        events = client.get("/api/v1/audit").json()
        event_types = {event["event_type"] for event in events}
        assert {"DATASET_FROZEN", "MODEL_BUILD_FINISHED", "VALIDATION_FINISHED", "MODEL_LOCKED", "MODEL_ACTIVATED"} <= event_types
        assert client.get("/api/v1/audit/verify").json() == {"valid": True}
