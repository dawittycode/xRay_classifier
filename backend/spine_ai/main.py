from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from spine_ai.api.routes import router
from spine_ai.auth.security import hash_password
from spine_ai.db.models import Role, SystemConfig, User
from spine_ai.db.session import SessionLocal, init_db
from spine_ai.logging_config import configure_logging
from spine_ai.settings import settings

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings.ensure_dirs()
    init_db()
    with SessionLocal() as db:
        for configuration in db.query(SystemConfig).all():
            if hasattr(settings, configuration.key):
                setattr(settings, configuration.key, configuration.value)
        if not db.query(User).filter(User.username == "admin").first():
            password = settings.admin_bootstrap_password()
            if password:
                db.add(User(username="admin", password_hash=hash_password(password), role=Role.ADMIN))
                db.commit()
            else:
                logger.error(
                    "Admin bootstrap credential is required",
                    extra={"context": {"error_code": "ADMIN_BOOTSTRAP_REQUIRED"}},
                )
    logger.info("API started", extra={"context": {"environment": settings.app_env, "telemetry": False}})
    yield


app = FastAPI(
    title="Spine Triage AI",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", "X-CSRF-Token", "X-Request-ID"],
)
app.include_router(router)


@app.middleware("http")
async def request_id_header(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex)[:128]
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response
