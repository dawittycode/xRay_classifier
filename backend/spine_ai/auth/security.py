from __future__ import annotations

import secrets
import time
from collections import defaultdict, deque
from typing import Annotated

from argon2 import PasswordHasher
from fastapi import Cookie, Depends, HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, TimestampSigner
from sqlalchemy import select
from sqlalchemy.orm import Session

from spine_ai.db.models import Role, User
from spine_ai.db.session import get_db
from spine_ai.settings import settings

_passwords = PasswordHasher()
_attempts: dict[str, deque[float]] = defaultdict(deque)


def hash_password(password: str) -> str:
    return _passwords.hash(password)


def verify_password(password: str, digest: str) -> bool:
    try:
        return _passwords.verify(digest, password)
    except Exception:
        return False


def _signer() -> TimestampSigner:
    return TimestampSigner(settings.secret(settings.session_secret_file))


def session_value(username: str) -> str:
    return _signer().sign(username).decode("ascii")


def csrf_value() -> str:
    return secrets.token_urlsafe(24)


def authenticate(username: str, password: str, client: str) -> User | None:
    now = time.time()
    queue = _attempts[client]
    while queue and now - queue[0] > 60:
        queue.popleft()
    if len(queue) >= 10:
        return None
    with next(get_db()) as db:
        user = db.scalar(select(User).where(User.username == username, User.active.is_(True)))
        if not user or not user.password_hash or not verify_password(password, user.password_hash):
            queue.append(now)
            return None
        queue.clear()
        return user


def get_current_user(
    session_cookie: Annotated[str | None, Cookie(alias="spine_session")] = None,
    db: Session = Depends(get_db),
) -> User:
    if not session_cookie:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="authentication required")
    try:
        username = _signer().unsign(session_cookie, max_age=settings.session_ttl_seconds).decode("utf-8")
    except (BadSignature, SignatureExpired) as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="session expired") from exc
    user = db.scalar(select(User).where(User.username == username, User.active.is_(True)))
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="account unavailable")
    return user


def require_roles(*roles: Role):
    def dependency(user: User = Depends(get_current_user)) -> User:
        role_value = user.role.value if hasattr(user.role, "value") else user.role
        if role_value not in {role.value for role in roles}:
            raise HTTPException(status_code=403, detail="insufficient role")
        return user

    return dependency


def require_csrf(request: Request, csrf_cookie: Annotated[str | None, Cookie(alias="spine_csrf")] = None) -> None:
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    if not csrf_cookie or request.headers.get("X-CSRF-Token") != csrf_cookie:
        raise HTTPException(status_code=403, detail="CSRF validation failed")
