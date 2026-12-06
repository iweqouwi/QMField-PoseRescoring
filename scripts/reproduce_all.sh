#!/usr/bin/env bash
# Re-run the four archived evaluations and verify byte-identical metrics.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "$HERE/env.sh"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail=0

check () {
    local label="$1" shipped="$2" produced="$3"
    if cmp -s "$shipped" "$produced"; then
        printf 'PASS  %-22s byte-identical\n' "$label"
    else
        printf 'FAIL  %-22s differs from the archive\n' "$label"
        diff -u "$shipped" "$produced" | head -60 || true
        fail=1
    fi
}

run () {
    local label="$1" dir="$2"; shift 2
    mkdir -p "$TMP/$label"
    cp "$dir/metrics.json" "$TMP/$label/shipped.json"
    echo "----- $label: $*"
    "$@"
    check "$label" "$TMP/$label/shipped.json" "$dir/metrics.json"
}

cd "$REPO_ROOT"

run "E2 full (405)"      "data/e2/eval_e2"       "$PYTHON" -m pose_ranker evaluate-e2
run "E2 compact (405)"   "data/e2/eval_e2_slim"  "$PYTHON" -m pose_ranker evaluate-e2 --family slim
run "CASF L2 full (285)" "data/e2/eval_casf"     "$PYTHON" -m pose_ranker evaluate-casf

mkdir -p "$TMP/casf_slim"
cp data/e2/eval_casf_slim/metrics.json "$TMP/casf_slim/shipped.json"
echo "----- CASF L2 compact (285): scripts/reproduce_casf_slim.py"
"$PYTHON" scripts/reproduce_casf_slim.py >/dev/null
check "CASF L2 compact (285)" "$TMP/casf_slim/shipped.json" "data/e2/eval_casf_slim/metrics.json"

# Cohort re-freeze must reproduce the shipped membership lock exactly.
echo "----- cohort gate"
"$PYTHON" -m pose_ranker cohort --output "$TMP/cohort" >/dev/null
if cmp -s "$TMP/cohort/e2_cohort_lock.json" data/e2/e2_cohort_lock.json; then
    printf 'PASS  %-22s byte-identical\n' "cohort lock"
else
    printf 'FAIL  %-22s differs from the archive\n' "cohort lock"
    diff -u data/e2/e2_cohort_lock.json "$TMP/cohort/e2_cohort_lock.json" | head -40 || true
    fail=1
fi

echo
if [ "$fail" -eq 0 ]; then
    echo "ALL REPRODUCTIONS BYTE-IDENTICAL"
else
    echo "REPRODUCTION MISMATCH — see diffs above"
fi
exit "$fail"
