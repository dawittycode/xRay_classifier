from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--input", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    if not args.input.is_dir(): raise SystemExit("input dataset path does not exist")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for path in sorted(p for p in args.input.rglob("*") if p.is_file()):
        manifest[str(path.relative_to(args.input))] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}: shutil.copy2(path, args.output / path.name)
    provenance = {"dataset_name": "Cervical Spine X-ray Atlas (CSXA)", "version": "V3.0", "doi": "10.1038/s41597-024-03383-0", "source_url": "https://www.nature.com/articles/s41597-024-03383-0", "local_path": str(args.input.resolve()), "licence_identifier": "CC-BY-4.0", "allowed_purposes": ["engineering", "attribution-required"], "imported_file_count": len(manifest), "dataset_sha256_manifest": manifest}
    (args.output / "dataset_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
