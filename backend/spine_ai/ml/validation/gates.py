from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LockGateResult:
    allowed: bool
    status: str
    reasons: tuple[str, ...]


def evaluate_lock_gate(metrics: dict[str, Any], config: dict[str, Any], research_override: bool = False) -> LockGateResult:
    reasons: list[str] = []
    if not metrics.get("validation_frozen", False):
        reasons.append("validation dataset is not frozen")
    if metrics.get("split_leakage", True):
        reasons.append("split leakage detected")
    observed = float(metrics.get("sensitivity", 0.0))
    target = float(config.get("target_sensitivity", 0.95))
    if observed < target:
        reasons.append("target sensitivity was not achieved")
    abnormal = int(metrics.get("abnormal_validation_studies", 0))
    non_abnormal = int(metrics.get("non_abnormal_validation_studies", 0))
    min_abnormal = int(config.get("min_abnormal_validation_studies", 100))
    min_non_abnormal = int(config.get("min_non_abnormal_validation_studies", 200))
    if abnormal < min_abnormal:
        reasons.append("insufficient abnormal validation studies")
    if non_abnormal < min_non_abnormal:
        reasons.append("insufficient non-abnormal validation studies")
    if research_override and metrics.get("allow_research_lock", False):
        return LockGateResult(True, "VALIDATED_RESEARCH", tuple(reasons))
    return LockGateResult(not reasons, "LOCKED" if not reasons else "DRAFT", tuple(reasons))
