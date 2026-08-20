from __future__ import annotations

import ipaddress
import logging

from pydicom.dataset import Dataset
from pynetdicom import AE, evt
from pynetdicom.sop_class import (
    ComputedRadiographyImageStorage,
    DigitalXRayImageStorageForPresentation,
    Verification,
)

from spine_ai.db.models import Job
from spine_ai.db.session import SessionLocal, init_db
from spine_ai.settings import settings

logger = logging.getLogger(__name__)


def start_scp() -> None:
    settings.ensure_dirs()
    init_db()
    ae = AE(ae_title=settings.dicom_ae_title)
    for sop_class in (Verification, ComputedRadiographyImageStorage, DigitalXRayImageStorageForPresentation):
        ae.add_supported_context(sop_class)

    def on_echo(event):
        if not _source_allowed(event):
            return 0x0124
        return 0x0000

    def on_store(event):
        if not _source_allowed(event):
            return 0x0124
        dataset: Dataset = event.dataset
        if str(getattr(dataset, "Modality", "")).upper() not in {"DX", "CR"}:
            return 0x0122
        dataset.file_meta = event.file_meta
        raw = __import__("io").BytesIO()
        dataset.save_as(raw, enforce_file_format=True)
        quarantine = settings.data_root / "quarantine"
        quarantine.mkdir(parents=True, exist_ok=True)
        token = __import__("hashlib").sha256(raw.getvalue()).hexdigest()
        (quarantine / f"{token}.dcm").write_bytes(raw.getvalue())
        with SessionLocal() as db:
            db.add(
                Job(
                    type="INGESTION",
                    parameters={
                        "quarantine_path": str(quarantine / f"{token}.dcm"),
                        "source_ae": str(event.assoc.requestor.ae_title).strip(),
                    },
                )
            )
            db.commit()
        # API/worker ingestion is intentionally decoupled from the association thread.
        logger.info("DICOM C-STORE accepted", extra={"context": {"event": "C_STORE_ACCEPTED", "modality": str(getattr(dataset, "Modality", ""))}})
        return 0x0000

    handlers = [(evt.EVT_C_ECHO, on_echo), (evt.EVT_C_STORE, on_store)]
    ae.start_server((settings.dicom_bind_host, settings.dicom_bind_port), evt_handlers=handlers, block=True)


def _source_allowed(event) -> bool:
    calling_ae = str(event.assoc.requestor.ae_title).strip()
    if settings.allowed_calling_aes and calling_ae not in settings.allowed_calling_aes:
        return False
    networks = settings.allowed_source_networks
    if not networks:
        return True
    try:
        address = ipaddress.ip_address(event.assoc.requestor.address)
        return any(address in ipaddress.ip_network(network, strict=False) for network in networks)
    except ValueError:
        return False
