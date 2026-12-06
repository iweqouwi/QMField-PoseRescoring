#!/usr/bin/env bash
# Re-freeze the E2 G1/G2 cohort into a temporary directory and compare with the
# shipped lock.  The shipped files are never modified.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$HERE/env.sh"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$REPO_ROOT"
"$PYTHON" -m pose_ranker cohort --output "$TMP/cohort" >/dev/null

status=0
for name in e2_cohort.csv e2_cohort_lock.json; do
    if cmp -s "data/e2/$name" "$TMP/cohort/$name"; then
        printf 'PASS  %-22s byte-identical\n' "$name"
    else
        printf 'FAIL  %-22s differs from the archive\n' "$name"
        diff -u "data/e2/$name" "$TMP/cohort/$name" | head -40 || true
        status=1
    fi
done
exit "$status"
