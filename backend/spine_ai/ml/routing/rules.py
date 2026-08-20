from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

ROUTES = (
    "CERVICAL_AP",
    "CERVICAL_LATERAL",
    "THORACIC_AP",
    "THORACIC_LATERAL",
    "LUMBAR_AP",
    "LUMBAR_LATERAL",
    "SPINE_OTHER",
    "UNSUPPORTED",
)


@dataclass(frozen=True)
class RouteResult:
    route: str
    confidence: float
    rationale: str


class VisualRouteClassifier(Protocol):
    def classify(self, dataset: Any) -> RouteResult: ...


def _text(dataset: Any) -> str:
    keys = ("BodyPartExamined", "ViewPosition", "SeriesDescription", "ProtocolName", "StudyDescription")
    return " ".join(str(getattr(dataset, key, "")) for key in keys).upper()


def route_dataset(dataset: Any, visual_classifier: VisualRouteClassifier | None = None) -> RouteResult:
    text = _text(dataset)
    body = str(getattr(dataset, "BodyPartExamined", "")).upper()
    view = str(getattr(dataset, "ViewPosition", "")).upper()
    is_ap = view in {"AP", "PA"} or bool(re.search(r"\b(AP|PA)\b", text))
    is_lat = view in {"LAT", "LATERAL"} or bool(re.search(r"\b(LAT|LATERAL)\b", text))
    region: str | None = None
    for name, token in (("CERVICAL", "CERV"), ("THORACIC", "THOR"), ("LUMBAR", "LUMB")):
        if token in text or name in body:
            region = name
            break
    if region and is_ap:
        return RouteResult(f"{region}_AP", 0.99, "metadata_region_and_projection")
    if region and is_lat:
        return RouteResult(f"{region}_LATERAL", 0.99, "metadata_region_and_projection")
    if region:
        return RouteResult("SPINE_OTHER", 0.55, "metadata_region_without_projection")
    if "SPINE" in text and (is_ap or is_lat):
        return RouteResult("SPINE_OTHER", 0.6, "metadata_spine_without_region")
    if visual_classifier is not None:
        visual = visual_classifier.classify(dataset)
        if visual.route in ROUTES and 0.0 <= visual.confidence <= 1.0:
            return visual
    return RouteResult("UNSUPPORTED", 0.0, "insufficient_route_metadata")
