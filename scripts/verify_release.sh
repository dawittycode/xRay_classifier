#!/usr/bin/env bash
set -euo pipefail
release_dir="${1:-dist/offline-release}"
test -f "$release_dir/SHA256SUMS"
(cd "$release_dir" && sha256sum -c SHA256SUMS)
echo "offline release verified"
