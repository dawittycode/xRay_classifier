from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from spine_ai.db.models import AuditEvent


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def append_event(
    db: Session,
    event_type: str,
    entity_type: str,
    entity_id: str,
    payload: dict[str, Any],
    actor_user_id: Any = None,
) -> AuditEvent:
    if db.bind and db.bind.dialect.name == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(88273142)"))
    statement = select(AuditEvent).order_by(AuditEvent.sequence.desc()).limit(1)
    previous = db.scalar(statement)
    previous_hash = previous.event_hash if previous else "0" * 64
    body = {
        "event_type": event_type,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "payload": payload,
        "previous_hash": previous_hash,
    }
    event_hash = hashlib.sha256((previous_hash + _canonical(body)).encode()).hexdigest()
    event = AuditEvent(
        actor_user_id=actor_user_id,
        event_type=event_type,
        entity_type=entity_type,
        entity_id=entity_id,
        payload=payload,
        previous_hash=previous_hash,
        event_hash=event_hash,
    )
    db.add(event)
    db.flush()
    return event


def verify_chain(db: Session) -> bool:
    previous_hash = "0" * 64
    events = db.scalars(select(AuditEvent).order_by(AuditEvent.sequence)).all()
    for event in events:
        body = {
            "event_type": event.event_type,
            "entity_type": event.entity_type,
            "entity_id": event.entity_id,
            "payload": event.payload,
            "previous_hash": previous_hash,
        }
        expected = hashlib.sha256((previous_hash + _canonical(body)).encode()).hexdigest()
        if event.previous_hash != previous_hash or event.event_hash != expected:
            return False
        previous_hash = event.event_hash
    return True
