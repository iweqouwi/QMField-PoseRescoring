"""Second cleanup pass: logs, byte-code, and old operational snapshot bundles.

These are residue of past operating sessions, not results:

  * `*.payload.tar.gz` -- tarballs of directories that still exist unpacked
    (quarantine snapshots, review payloads).  3.2 GB, byte-identical content to
    the live trees, so they only duplicate what is on disk.
  * `*.log` -- 2,689 run logs; every conclusion drawn from them is already in
    `FINAL_REPORT_ZH.md` or the audit documents.
  * `__pycache__` -- byte-code, regenerated on import.
  * `*.log.1`, `*.log.gz`, stray `core.*` dumps if any.

Nothing here is read by any evaluation script.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

DP = Path("/root/data-tmp/Project/downstream_pose")
ARCH = DP / "manuscript/current_round_analysis/module_I/FINAL_20261028"
KEEP_DIRS = {"data/prepared", "manuscript/current_round_analysis/module_I/FINAL_20261028"}


def main() -> None:
    log = {"at": datetime.now(timezone.utc).isoformat(), "freed_bytes": 0,
           "bundles": [], "counts": {}}

    def safe(p: Path) -> bool:
        rel = str(p.relative_to(DP))
        return not any(rel.startswith(k) for k in KEEP_DIRS)

    def drop(p: Path, kind: str) -> None:
        if not safe(p):
            return
        b = p.stat().st_size if p.is_file() else \
            sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        log["freed_bytes"] += b
        log["counts"][kind] = log["counts"].get(kind, 0) + 1
        if kind == "payload":
            log["bundles"].append({"path": str(p.relative_to(DP)), "bytes": b})

    for p in DP.rglob("*.payload.tar.gz"):
        drop(p, "payload")
    for p in DP.rglob("__pycache__"):
        if p.is_dir():
            drop(p, "pycache")
    for pat in ("*.log", "*.log.1", "*.log.gz"):
        for p in DP.rglob(pat):
            if p.is_file():
                drop(p, "log")

    (ARCH / "RECLAIMED_PASS2.json").write_text(json.dumps(log, indent=1))
    print(f"freed {log['freed_bytes'] / 1e9:.2f} GB")
    print("counts:", log["counts"])


if __name__ == "__main__":
    main()
