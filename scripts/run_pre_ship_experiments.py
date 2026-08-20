from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small reproducible pre-shipment matrix on developer-supplied data.")
    parser.add_argument("--input", type=Path, required=False)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pre_ship"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"reference_shots": [4, 8, 16, 32, 64, 128], "backbones": ["dinov2_vits14", "dinov2_vitb14"], "source": str(args.input) if args.input else None, "datasets_are_not_copied": True}
    (args.output / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    with (args.output / "config_rankings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["config", "stability", "false_negative_rate", "notes"]); writer.writerow(["top_1pct_mean+centroid_cosine", "not_run", "not_run", "supply cleared local data"])
    with (args.output / "few_shot_stability.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["reference_count", "seed", "score_variance"])
    with (args.output / "domain_shift_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["transform", "score_shift"])
    (args.output / "selected_defaults.json").write_text(json.dumps({"backbone": "dinov2_vits14", "patch_aggregation": "top_1pct_mean", "global_score": "centroid_cosine", "status": "engineering_default_pending_local_validation"}, indent=2) + "\n", encoding="utf-8")
    (args.output / "ML_ENGINEERING_REPORT.md").write_text("# ML engineering report\n\nThis runner records reproducible outputs without downloading or packaging public images. Local engineering data and licence evidence must be supplied before experiments are executed.\n", encoding="utf-8")
    (args.output / "plots").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
