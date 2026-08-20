from __future__ import annotations

import numpy as np
from pydicom import dcmread
from spine_ai.dicom.ingest import read_dicom
from spine_ai.ml.preprocessing.pipeline import preprocess_array, preprocess_dataset
from spine_ai.ml.routing.rules import route_dataset


def test_metadata_routes_are_canonical() -> None:
    dataset = dcmread("fixtures/synthetic/cervical_lateral_000.dcm")
    assert route_dataset(dataset).route == "CERVICAL_LATERAL"
    dataset = dcmread("fixtures/synthetic/lumbar_ap_000.dcm")
    assert route_dataset(dataset).route == "LUMBAR_AP"


def test_unknown_route_does_not_guess() -> None:
    dataset = dcmread("fixtures/synthetic/lumbar_ap_000.dcm")
    del dataset.BodyPartExamined
    del dataset.ViewPosition
    del dataset.SeriesDescription
    assert route_dataset(dataset).route == "UNSUPPORTED"


def test_monochrome_orientation_is_equivalent() -> None:
    dataset = dcmread("fixtures/synthetic/lumbar_ap_000.dcm")
    pixels = dataset.pixel_array
    inverted = dataset.copy()
    inverted.PhotometricInterpretation = "MONOCHROME1"
    inverted.PixelData = (pixels.max() - pixels).astype(np.uint16).tobytes()
    first = preprocess_dataset(dataset, target_size=64).image
    second = preprocess_dataset(inverted, target_size=64).image
    assert np.mean(np.abs(first - second)) < 0.03


def test_aspect_and_peripheral_mask() -> None:
    image = np.zeros((100, 40), dtype=np.float32)
    image[20:80, 15:25] = 0.5
    image[0:3, 0:3] = 1.0
    result = preprocess_array(image, target_size=64)
    assert result.qc.aspect_ratio == 0.4
    assert float(result.mask[:2].mean()) < 0.6
    assert float(result.mask[25:45, 28:36].mean()) > 0.0


def test_corrupt_dicom_is_safe() -> None:
    try:
        read_dicom(b"not a dicom")
    except ValueError as exc:
        assert str(exc) == "DICOM could not be decoded"
    else:
        raise AssertionError("corrupt DICOM was accepted")
