"""Discard the superseded E2 sub-cohort artefacts.

Policy (user instruction, 2026-10-28): the final documentation reports only the
frozen 405-case cohort; results and files belonging to earlier denominators are
dropped.

Two tiers so nothing is lost silently:

  * big, regenerable artefacts (GPU feature receipts, descriptor caches, the
    block-additive runs used by a superseded section) are **deleted** -- they can
    be recomputed from `data/prepared` and the docking outputs;
  * small provenance JSONs that document how the 405 cohort was assembled are
    **moved** to `_superseded/`, because the report's section 6 quotes their
    counts and a reviewer may want to check them.

A deletion log is written so the cleanup itself is auditable.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

EXP = Path("/root/data-tmp/Project/downstream_pose/manuscript/current_round_analysis/"
           "module_I/expansion_20261027")
SUP = EXP / "_superseded"

# Regenerable bulk: GPU receipts for cohorts already published into the pool,
# the descriptor cache, and the block-additive runs of a dropped section.
DELETE_DIRS = [
    "pv2_features",              # R1 receipts (published)
    "pv2_round2_features",       # R2 receipts (published)
    "pv2_round3_features",       # R3 receipts (published)
    "pv2_ad4fix_features",       # R4 receipts (published)
    "pv2_widened_features",      # R5 receipts (published)
    "descriptor_cache",           # 57 MB cache, rebuildable
    "runs_block",                 # block-additive ablation of the 585 set (dropped)
    "runs_block_r500",            # ditto, 500-round variant (dropped)
    "__pycache__",
    "diag_5q1v", "diag_6jmd", "diag_router_5q1v",
    "_residue_old",
]

# Small provenance: moved, not deleted.
MOVE_FILES = [
    "pool_v2_blind.json", "pool_v2_blind.csv",
    "pool_widened.json", "pool_survey.json",
    "pv2_feature_outcome.json", "pv2_round2_outcome.json",
    "pv2_round3_outcome.json", "pv2_ad4fix_outcome.json",
    "pv2_widened_outcome.json", "pv2_all_rounds.json",
    "pv2_round3_plan.json", "pv2_widened_plan.json", "pv2_widened_plan2.json",
    "pv2_substitutes.json", "pv2_ad4fix_plan.json",
    "pv2_positive_map.json", "ad4_reader_preview.json",
    "ad4_pool_impact.json", "feature_plan_repair.json",
    "rescue_scope.json", "rescue_dropped.txt",
    "fps_pool_audit.json", "pv2_published_all.json", "pv2_widened_ok.json",
    "e2_feature_report.json",
]

# Superseded result documents (the 399- and 368-case write-ups).
MOVE_DOCS = ["RESULTS_ZH.md"]


def main() -> None:
    SUP.mkdir(exist_ok=True)
    log = {"at": datetime.now(timezone.utc).isoformat(),
           "deleted": [], "moved": [], "freed_bytes": 0}

    for name in DELETE_DIRS:
        p = EXP / name
        if not p.is_dir():
            continue
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        shutil.rmtree(p)
        log["deleted"].append({"path": name, "bytes": size})
        log["freed_bytes"] += size
        print(f"  deleted {name} ({size / 1e6:.0f} MB)")

    for name in MOVE_FILES + MOVE_DOCS:
        src = EXP / name
        if not src.is_file():
            continue
        dst = SUP / name
        if dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))
        log["moved"].append({"path": name, "bytes": dst.stat().st_size})
        print(f"  moved   {name}")

    (SUP / "CLEANUP_LOG.json").write_text(json.dumps(log, indent=1))
    print(f"freed {log['freed_bytes'] / 1e9:.2f} GB | moved {len(log['moved'])} files")


if __name__ == "__main__":
    main()
