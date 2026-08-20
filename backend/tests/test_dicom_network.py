from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from pydicom import dcmread
from pynetdicom import AE
from pynetdicom.sop_class import DigitalXRayImageStorageForPresentation, Verification


def _available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@pytest.mark.integration
def test_c_echo_c_store_and_worker_ingestion(tmp_path: Path) -> None:
    port = _available_port()
    database = tmp_path / "network.db"
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path("backend").resolve()),
        "DATABASE_URL": f"sqlite:///{database.as_posix()}",
        "DATA_ROOT": str(tmp_path / "original"),
        "DERIVED_ROOT": str(tmp_path / "derived"),
        "MODEL_ROOT": str(tmp_path / "models"),
        "CLIENT_SECRET_FILE": str(tmp_path / "client_secret"),
        "SESSION_SECRET_FILE": str(tmp_path / "session_secret"),
        "DICOM_BIND_HOST": "127.0.0.1",
        "DICOM_BIND_PORT": str(port),
        "TEST_BACKBONE": "tiny",
    }
    process = subprocess.Popen(
        [sys.executable, "-c", "from spine_ai.dicom.scp import start_scp; start_scp()"],
        cwd=Path.cwd(),
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        echo_status = None
        for _ in range(30):
            ae = AE(ae_title="TEST_SCU")
            ae.add_requested_context(Verification)
            association = ae.associate("127.0.0.1", port, ae_title="SPINE_TRIAGE")
            if association.is_established:
                echo_status = association.send_c_echo()
                association.release()
                break
            time.sleep(0.2)
        assert echo_status is not None and echo_status.Status == 0x0000

        dataset = dcmread("fixtures/synthetic/cervical_ap_000.dcm")
        store_ae = AE(ae_title="TEST_SCU")
        store_ae.add_requested_context(DigitalXRayImageStorageForPresentation)
        association = store_ae.associate("127.0.0.1", port, ae_title="SPINE_TRIAGE")
        assert association.is_established
        store_status = association.send_c_store(dataset)
        association.release()
        assert store_status.Status == 0x0000
    finally:
        process.terminate()
        process.wait(timeout=10)

    worker = subprocess.run(
        [
            sys.executable,
            "-c",
            "from spine_ai.db.session import SessionLocal; from spine_ai.jobs.worker import run_one; "
            "db=SessionLocal(); ok=run_one(db, 'network-test'); db.close(); raise SystemExit(0 if ok else 1)",
        ],
        cwd=Path.cwd(),
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert worker.returncode == 0, worker.stderr
    with sqlite3.connect(database) as connection:
        assert connection.execute("select count(*) from studies").fetchone()[0] == 1
        assert connection.execute("select count(*) from images").fetchone()[0] == 1
        assert connection.execute("select count(*) from jobs where status='SUCCEEDED'").fetchone()[0] == 1
    assert len(list((tmp_path / "derived").rglob("*.npz"))) == 1
