from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from spine_ai.main import app
from spine_ai.settings import settings


@pytest.mark.integration
def test_login_and_ingest_are_local_and_safe() -> None:
    settings.research_uploads = True
    settings.csrf_secure = False
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin"})
        assert login.status_code == 200
        csrf = login.cookies.get("spine_csrf")
        assert csrf
        with open("fixtures/synthetic/phi_isolation_fixture.dcm", "rb") as handle:
            response = client.post(
                "/api/v1/inference/file",
                files={"file": ("fixture.dcm", handle, "application/dicom")},
                headers={"X-CSRF-Token": csrf},
            )
        assert response.status_code == 200
        assert response.json()["decision"] in {"PRIORITY_REVIEW", "UNSUPPORTED_QC"}
        studies = client.get("/api/v1/studies")
        assert studies.status_code == 200
        assert len(studies.json()) >= 1
