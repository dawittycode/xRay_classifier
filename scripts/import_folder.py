from __future__ import annotations

import argparse
from pathlib import Path

from spine_ai.db.models import Image, Study
from spine_ai.db.session import SessionLocal, init_db
from spine_ai.dicom.ingest import ingest_dataset, read_dicom
from spine_ai.settings import settings
from spine_ai.storage.files import LocalStorage
from sqlalchemy import select


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    settings.ensure_dirs()
    init_db()
    store = LocalStorage(settings.data_root, settings.secret(settings.client_secret_file))
    imported = 0
    for path in sorted(args.input.rglob("*.dcm")):
        try:
            raw = path.read_bytes()
            dataset = read_dicom(raw)
            item = ingest_dataset(dataset, raw, store, settings.derived_root)
            with SessionLocal() as db:
                pseudo_study = store.pseudo_id(item.study_uid, "study")
                study = db.scalar(select(Study).where(Study.pseudo_study_id == pseudo_study))
                if not study:
                    study = Study(pseudo_study_id=pseudo_study)
                    db.add(study)
                    db.flush()
                db.add(Image(study_id=study.id, pseudo_instance_id=store.pseudo_id(item.instance_uid, "instance"), local_original_path=str(item.stored_path), derived_cache_path=str(item.derived_path) if item.derived_path else None, modality=item.modality, route=item.route, routing_confidence=item.confidence, qc_status=item.qc_status, pixel_hash=item.pixel_hash))
                db.commit()
            imported += 1
        except ValueError as exc:
            print(f"skipped {path.name}: {exc}")
    print(f"imported {imported} synthetic/local DICOM files")


if __name__ == "__main__":
    main()
