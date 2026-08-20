from __future__ import annotations

from spine_ai.audit.chain import append_event, verify_chain
from spine_ai.db.models import AuditEvent
from spine_ai.db.session import SessionLocal
from spine_ai.ml.calibration.logistic import fit_calibrator
from spine_ai.ml.validation.gates import evaluate_lock_gate
from spine_ai.ml.validation.metrics import validation_metrics


def test_metrics_and_intervals() -> None:
    metrics = validation_metrics([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.9], 0.5)
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["sensitivity_ci95"][1] <= 1.0


def test_calibrator_round_trip(tmp_path) -> None:
    import numpy as np

    x = np.asarray([[0.1], [0.2], [2.0], [2.2], [0.3], [1.8]], dtype=float)
    y = np.asarray([0, 0, 1, 1, 0, 1])
    calibrator = fit_calibrator(x, y)
    path = tmp_path / "calibration.json"
    calibrator.save(path)
    from spine_ai.ml.calibration.logistic import ScoreCalibrator

    loaded = ScoreCalibrator.load(path)
    assert np.allclose(calibrator.predict_probability(x), loaded.predict_probability(x))


def test_audit_chain_detects_tampering() -> None:
    with SessionLocal() as db:
        for index in range(20):
            append_event(db, "TEST", "Fixture", str(index), {"index": index})
        db.commit()
        assert verify_chain(db)
        event = db.query(AuditEvent).first()
        assert event is not None
        event.payload = {"index": "tampered"}
        db.commit()
        assert not verify_chain(db)


def test_lock_gate_is_conservative() -> None:
    result = evaluate_lock_gate({"validation_frozen": True, "split_leakage": False, "sensitivity": 0.9, "abnormal_validation_studies": 1, "non_abnormal_validation_studies": 1}, {"target_sensitivity": 0.95}, research_override=False)
    assert not result.allowed
    research = evaluate_lock_gate({"validation_frozen": True, "split_leakage": False, "sensitivity": 0.9, "allow_research_lock": True}, {"target_sensitivity": 0.95}, research_override=True)
    assert research.allowed and research.status == "VALIDATED_RESEARCH"
