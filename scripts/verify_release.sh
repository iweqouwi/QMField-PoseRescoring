#!/usr/bin/env bash
# Verify the shipped files and every integrity lock.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$HERE/env.sh"

cd "$REPO_ROOT"

echo "== repository manifest =="
"$PYTHON" scripts/verify_release.py "$@"

echo
echo "== evidence archive (its own manifest) =="
( cd evidence/FINAL_20261028 && sha256sum -c --quiet MANIFEST.sha256 ) \
    && echo "PASS  evidence/FINAL_20261028/MANIFEST.sha256"
