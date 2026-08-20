from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("model_assets/manifest.json"))
    parser.add_argument("--runtime-path", default=None, help="Path visible inside the offline runtime container")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise SystemExit("weight file does not exist")
    lowered = args.weights.name.lower()
    if any(forbidden in lowered for forbidden in ("xray-dino", "xray_dino", "rad-dino", "rad_dino", "vindr")):
        raise SystemExit("research/restricted radiograph weights cannot be registered as the production default")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    runtime_path = args.runtime_path or str(args.weights.resolve())
    args.manifest.write_text(json.dumps({"backbone_id": "dinov2_vits14", "licence": "Apache-2.0", "path": runtime_path, "sha256": digest, "source": "locally supplied approved standard DINOv2 asset"}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(digest)


if __name__ == "__main__":
    main()
