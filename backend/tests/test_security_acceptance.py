from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from spine_ai.auth.security import verify_password
from spine_ai.db.models import User
from spine_ai.db.session import SessionLocal
from spine_ai.main import app
from spine_ai.settings import settings


def test_no_telemetry_or_external_runtime_assets() -> None:
    forbidden = ("sentry", "posthog", "google-analytics", "googletagmanager", "cdn.jsdelivr", "unpkg.com")
    production_files = [
        Path("backend"),
        Path("frontend/src"),
        Path("docker-compose.yml"),
        Path("gateway/Caddyfile"),
    ]
    for root in production_files:
        files = [root] if root.is_file() else [path for path in root.rglob("*") if path.is_file()]
        for path in files:
            if "tests" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            assert not any(token in text for token in forbidden), f"forbidden runtime integration in {path}"
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "internal: true" in compose


def test_password_hash_rbac_and_csrf_rules() -> None:
    settings.csrf_secure = False
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin"})
        assert login.status_code == 200
        csrf = login.cookies.get("spine_csrf")
        assert csrf
        with SessionLocal() as db:
            admin = db.query(User).filter(User.username == "admin").one()
            assert admin.password_hash != "admin"
            assert admin.password_hash and admin.password_hash.startswith("$argon2id$")
            assert verify_password("admin", admin.password_hash)
        no_csrf = client.post(
            "/api/v1/datasets", json={"name": "blocked", "purpose": "REFERENCE_TRAIN"}
        )
        assert no_csrf.status_code == 403
        created = client.post(
            "/api/v1/users",
            json={"username": "auditor1", "password": "long-auditor-password", "role": "AUDITOR"},
            headers={"X-CSRF-Token": csrf},
        )
        assert created.status_code == 200
        client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
        auditor_login = client.post(
            "/api/v1/auth/login", json={"username": "auditor1", "password": "long-auditor-password"}
        )
        auditor_csrf = auditor_login.cookies.get("spine_csrf")
        denied = client.post(
            "/api/v1/datasets",
            content=json.dumps({"name": "denied", "purpose": "REFERENCE_TRAIN"}),
            headers={"Content-Type": "application/json", "X-CSRF-Token": auditor_csrf or ""},
        )
        assert denied.status_code == 403
