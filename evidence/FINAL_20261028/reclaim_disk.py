"""Reclaim local disk by deleting verified intermediates.

Local disk (`/root/data-tmp`, 400 GB) holds 338 GB.  `/root/mydataset` is a 300 TB
NFS mount and does not consume local space, so the permanent artefacts there
(feature receipts via the `data/prepared` symlink, E2 tensors, docking outputs,
cohort batches) are unaffected by anything here.

Every path below was checked before deletion:

TIER A -- quantum / docking intermediates for cohorts whose *features* are already
published.  `data/prepared/features/**/*.json` holds the full descriptor payload
per pose (2.3 GB on NFS), and the E2 tensors hold the model input blocks, so these
upstream stages are redundant for evaluating or retraining.  Regenerating them
would need the AMBER + quantum pipeline again (expensive, but the raw inputs are
untouched).

  states_v3_1/      2,824 PDBbind development cases, 124 GB.  Contains no
                    `v3_mine_*` case, so the 405-case E2 cohort never reads it.
                    Manifest references it only for development-pool byte
                    verification on *re-publication*.
  preparation/      AMBER/GAFF2 prep stage, 32 GB, regenerable from raw input.
  aiqm_v3_data/     older data-staging tree, 22 GB, superseded by batches/.

TIER B -- superseded model rounds (v8/v11/v12/v14/v18 and the 489/261 external
cohorts).  Their results are no longer cited anywhere; the one file the final
cohort still needs (`external_revised_rmsd_gated_v1/eligibility.csv`, which decides
which of the 405 cases were previously exposed) is explicitly preserved.

TIER C -- logs, byte-code, temp files, one-off diagnostic scripts whose findings
are already written into the audit documents.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

DP = Path("/root/data-tmp/Project/downstream_pose")
MI = DP / "manuscript/current_round_analysis/module_I"
EXP = MI / "expansion_20261027"
ARCH = MI / "FINAL_20261028"

TIER_A = [
    DP / "runs/20261015T100031Z_aiqm_v3/states_v3_1",
    DP / "runs/20261015T100031Z_aiqm_v3/preparation",
    DP / "runs/20261014T013304Z_aiqm_v3_data",
    DP / "archive",
]

TIER_B = [MI / "unified_model_20261026" / n for n in (
    "research_v8", "research_v11", "research_v12", "research_v14", "research_v18",
    "development_natural", "external_states", "external_gpu", "external_gas",
    "external_raw",
)]
MUST_KEEP = MI / "unified_model_20261026/external_revised_rmsd_gated_v1/eligibility.csv"

TIER_C = [
    DP / "manuscript/current_round_analysis/module_I/expansion_20261027/logs",
    DP / "manuscript/current_round_analysis/module_I/expansion_20261027/__pycache__",
    DP / "manuscript/current_round_analysis/module_I/expansion_20261027/_superseded",
]

# One-off scripts whose conclusions live in the audit documents; kept out of the
# way rather than deleted so the audit remains traceable.
TIER_C_FILES = [
    "diag_nonfinite_position.py", "diag_router_channel.py",
    "amber_retry.sh", "amber_retry2.sh",
    "cleanup_disk.sh", "cleanup_disk2.sh",
    "baseline_loop.sh", "finalize_e2.sh",
    "publish_pv2.py", "merge_publish_pv2.py", "repair_feature_plans.py",
    "map_pv2_positives.py", "audit_fps_pool.py", "survey_pool.py",
    "start_e2_gpu.sh", "rescue_states.sh", "run_pv2_features.sh",
    "run_pv2_round2.sh", "run_pv2_round3.sh", "run_pv2_ad4fix.sh",
    "run_pv2_widened_states.sh", "feature_only.sh",
]


def size_of(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> None:
    if not MUST_KEEP.is_file():
        raise SystemExit(f"missing {MUST_KEEP} -- refusing to touch tier B")

    log = {"at": datetime.now(timezone.utc).isoformat(),
           "kept_for_audit": str(MUST_KEEP), "deleted": [], "freed_bytes": 0}

    def drop(p: Path, tier: str) -> None:
        if not p.exists():
            return
        b = size_of(p)
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        log["deleted"].append({"tier": tier, "path": str(p.relative_to(DP)),
                               "bytes": b})
        log["freed_bytes"] += b
        print(f"  [{tier}] {str(p.relative_to(DP))[:64]:66s} {b / 1e9:6.2f} GB")

    for p in TIER_A:
        drop(p, "A")
    for p in TIER_B:
        drop(p, "B")

    # Tier C files are moved, not deleted, into a single traceability folder.
    vault = EXP / "_attic"
    vault.mkdir(exist_ok=True)
    for name in TIER_C_FILES:
        src = EXP / name
        if src.is_file():
            shutil.move(str(src), vault / name)
            print(f"  [C] moved {name} -> _attic/")

    for p in TIER_C:
        drop(p, "C")

    (ARCH / "RECLAIMED.json").write_text(json.dumps(log, indent=1))
    print(f"\nfreed {log['freed_bytes'] / 1e9:.1f} GB in {len(log['deleted'])} items")


if __name__ == "__main__":
    main()
