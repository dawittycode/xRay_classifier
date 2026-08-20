from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def pattern(route: str, anomaly: bool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    height, width = (384, 256) if "LATERAL" in route else (384, 300)
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(-1, 1, width)[None, :]
    spine = np.exp(-((x * 4.0) ** 2)) * (0.35 + 0.45 * y)
    discs = 0.12 * np.sin(y * 40 + x * 2) ** 2
    image = np.clip(0.08 + spine + discs + rng.normal(0, 0.015, (height, width)), 0, 1)
    if anomaly:
        image[height // 3 : height // 3 + 35, width // 3 : width // 3 + 55] = 1.0
    return (image * 4095).astype(np.uint16)


def make_dicom(route: str, anomaly: bool, seed: int, patient_phi: bool = False) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "DX"
    ds.PatientName = "PHI_TEST^NEVER_STORE" if patient_phi else "SYNTHETIC^TEST"
    ds.PatientID = "PID-SECRET-123" if patient_phi else f"SYN-{seed:04d}"
    ds.PatientBirthDate = "19600101" if patient_phi else ""
    ds.BodyPartExamined = route.split("_")[0]
    ds.ViewPosition = "AP" if route.endswith("AP") else "LAT"
    ds.SeriesDescription = route.replace("_", " ")
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.Rows, ds.Columns = pattern(route, anomaly, seed).shape
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = pattern(route, anomaly, seed).tobytes()
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    return ds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("fixtures/synthetic"))
    parser.add_argument("--count-per-route", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    routes = ["CERVICAL_AP", "CERVICAL_LATERAL", "THORACIC_AP", "THORACIC_LATERAL", "LUMBAR_AP", "LUMBAR_LATERAL"]
    for route_index, route in enumerate(routes):
        for index in range(args.count_per_route):
            path = args.output / f"{route.lower()}_{index:03d}.dcm"
            make_dicom(route, False, route_index * 1000 + index).save_as(
                path, enforce_file_format=True
            )
    make_dicom("LUMBAR_LATERAL", True, 9901).save_as(
        args.output / "lumbar_lateral_perturbed.dcm", enforce_file_format=True
    )
    make_dicom("LUMBAR_AP", False, 9999, patient_phi=True).save_as(
        args.output / "phi_isolation_fixture.dcm", enforce_file_format=True
    )
    print(f"created synthetic fixtures in {args.output}")


if __name__ == "__main__":
    main()
