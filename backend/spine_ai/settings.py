from __future__ import annotations

import secrets
from pathlib import Path
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str = "sqlite:///./spine_ai.db"
    database_password_file: Path | None = None
    data_root: Path = Path("./data/original")
    derived_root: Path = Path("./data/derived")
    model_root: Path = Path("./data/models")
    client_secret_file: Path = Path("./data/client_secret")
    session_secret_file: Path = Path("./data/session_secret")
    bootstrap_admin_password: str | None = None
    bootstrap_admin_password_file: Path | None = None
    model_asset_manifest: Path = Path("./model_assets/manifest.json")
    backbone_id: str = "dinov2_vits14"
    test_backbone: str = ""
    allow_research_lock: bool = False
    research_uploads: bool = False
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    dicom_ae_title: str = "SPINE_TRIAGE"
    dicom_bind_host: str = "0.0.0.0"
    dicom_bind_port: int = Field(default=11112, ge=1, le=65535)
    allowed_calling_ae_titles: str = ""
    allowed_source_cidrs: str = ""
    # Local development runs on plain HTTP; production Compose explicitly enables this.
    csrf_secure: bool = False
    session_ttl_seconds: int = 3600
    route_confidence_threshold: float = 0.7
    min_references_per_route: int = 16
    lock_min_abnormal_validation: int = 100
    lock_min_non_abnormal_validation: int = 200
    target_sensitivity: float = 0.95
    enable_frozen_feature_head: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def allowed_calling_aes(self) -> set[str]:
        return {x.strip() for x in self.allowed_calling_ae_titles.split(",") if x.strip()}

    @property
    def allowed_source_networks(self) -> set[str]:
        return {x.strip() for x in self.allowed_source_cidrs.split(",") if x.strip()}

    def ensure_dirs(self) -> None:
        for path in (self.data_root, self.derived_root, self.model_root):
            path.mkdir(parents=True, exist_ok=True)
        for path in (self.client_secret_file, self.session_secret_file):
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(secrets.token_hex(32), encoding="utf-8")

    def secret(self, path: Path) -> bytes:
        self.ensure_dirs()
        return path.read_text(encoding="utf-8").strip().encode("utf-8")

    def admin_bootstrap_password(self) -> str | None:
        if self.bootstrap_admin_password_file and self.bootstrap_admin_password_file.is_file():
            return self.bootstrap_admin_password_file.read_text(encoding="utf-8").strip()
        if self.bootstrap_admin_password:
            return self.bootstrap_admin_password
        return "admin" if self.app_env == "development" else None

    @property
    def resolved_database_url(self) -> str:
        """Resolve a container database password without placing it in Compose metadata."""
        marker = "__SPINE_DB_PASSWORD__"
        if marker not in self.database_url:
            return self.database_url
        if not self.database_password_file or not self.database_password_file.is_file():
            raise RuntimeError("database password secret is missing")
        password = self.database_password_file.read_text(encoding="utf-8").strip()
        if not password:
            raise RuntimeError("database password secret is empty")
        return self.database_url.replace(marker, quote_plus(password))


settings = Settings()
