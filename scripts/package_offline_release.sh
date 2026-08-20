#!/usr/bin/env bash
set -euo pipefail
release_dir="${1:-dist/offline-release}"
mkdir -p "$release_dir/images" "$release_dir/model_assets" "$release_dir/secrets"
SPINE_RELEASE_DIR="$release_dir" python - <<'PY'
import hashlib, json, os, secrets
from pathlib import Path
manifest = json.loads(Path("model_assets/manifest.json").read_text(encoding="utf-8"))
runtime_path = Path(str(manifest.get("path", "")))
source = Path("model_assets") / runtime_path.name
if manifest.get("backbone_id") != "dinov2_vits14" or manifest.get("licence") != "Apache-2.0":
    raise SystemExit("approved standard DINOv2 manifest is required")
if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != manifest.get("sha256"):
    raise SystemExit("approved DINOv2 asset is missing or does not match its manifest")
secret_path = Path(os.environ["SPINE_RELEASE_DIR"]) / "secrets" / "postgres_password"
secret_path.parent.mkdir(parents=True, exist_ok=True)
secret_path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
PY
chmod 600 "$release_dir/secrets/postgres_password"
docker compose build
docker save spine-triage-api:offline spine-triage-web:offline postgres:16 caddy:2-alpine -o "$release_dir/images/spine-triage-images.tar"
cp docker-compose.yml .env.example README.md SECURITY.md NOTICE.md "$release_dir/"
cp -r docs gateway LICENSES scripts "$release_dir/"
cp -r model_assets "$release_dir/"
(cd "$release_dir" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -czf "${release_dir%/}.tar.gz" -C "$(dirname "$release_dir")" "$(basename "$release_dir")"
