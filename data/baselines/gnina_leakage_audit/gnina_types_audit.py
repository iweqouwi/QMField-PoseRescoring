"""Level-A/B audit against the *actual* CrossDocked2020 v1.3 types files.

The NAS archive holds the 3-fold clustered-cross-validation (CCV) types files
(`it2_tt_v1.3_10p20n_{train,test}{0,1,2}.types`).  Each line is

    <label> <pK> <RMSD> <pocket>/<receptor file> <pocket>/<ligand file> # <vina>

from which we recover the pocket (UniProt-based protein family), the receptor
PDB code+chain, and the ligand PDB code + CCD id.  CrossDocked2020 splits on
*pockets*, so a pocket is entirely inside one fold's train or test list.

Outputs `_gnina_audit/types_audit.json` and prints the per-case verdict for the
E2 405 cohort.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUD = HERE / "_gnina_audit"
TYPES = AUD / "types"
CACHE = AUD / "cache"

REC = re.compile(r"^([0-9a-z]{4})_([A-Za-z0-9]+)_rec_")
LIG = re.compile(r"^[0-9a-z]{4}_[A-Za-z0-9]+_rec_([0-9a-z]{4})_([A-Za-z0-9]+)_lig_")


def parse(path: Path) -> dict:
    pockets, rec_codes, lig_pairs = set(), set(), set()
    with open(path, errors="ignore") as fh:
        for line in fh:
            f = line.split()
            if len(f) < 5:
                continue
            rp, lp = f[3], f[4]
            pocket, _, rfile = rp.partition("/")
            pockets.add(pocket)
            m = REC.match(rfile)
            if m:
                rec_codes.add(m.group(1))
            m2 = LIG.match(lp.partition("/")[2])
            if m2:
                lig_pairs.add((m2.group(1), m2.group(2).lower()))
    return dict(pockets=pockets, rec_codes=rec_codes, lig_pairs=lig_pairs,
                n_lines=sum(1 for _ in open(path, errors="ignore")))


def main() -> None:
    files = sorted(TYPES.rglob("*.types"))
    folds = {}
    for p in files:
        key = p.name.replace("it2_tt_v1.3_10p20n_", "").replace(".types", "")
        d = parse(p)
        folds[key] = d
        print(f"{key:<8} lines={d['n_lines']:>7} pockets={len(d['pockets']):>5} "
              f"rec_codes={len(d['rec_codes']):>6} lig_pairs={len(d['lig_pairs']):>7}",
              flush=True)

    train = {k: v for k, v in folds.items() if k.startswith("train")}
    test = {k: v for k, v in folds.items() if k.startswith("test")}
    train_pockets = set().union(*(v["pockets"] for v in train.values()))
    test_pockets = set().union(*(v["pockets"] for v in test.values()))
    train_rec = set().union(*(v["rec_codes"] for v in train.values()))
    test_rec = set().union(*(v["rec_codes"] for v in test.values()))
    train_lig = {x[0] for v in train.values() for x in v["lig_pairs"]}
    test_lig = {x[0] for v in test.values() for x in v["lig_pairs"]}

    audit = json.loads((AUD / "leak_audit.json").read_text())
    per = audit["per_case"]
    names = json.loads((CACHE / "uniprot_names.json").read_text())

    rows = {}
    for cid, r in per.items():
        code = r["code"]
        fam = {names.get(a, a) for a in r["uniprot"]}
        rows[cid] = dict(
            code=code, families=sorted(fam),
            entry_in_train_rec=code in train_rec,
            entry_in_test_rec=code in test_rec,
            entry_in_train_lig=code in train_lig,
            entry_in_test_lig=code in test_lig,
            family_in_train=sorted(fam & train_pockets),
            family_in_test=sorted(fam & test_pockets),
        )

    def cnt(key):
        return sum(1 for v in rows.values() if v[key] is True or (isinstance(v[key], list) and v[key]))

    summary = dict(
        folds={k: dict(pockets=len(v["pockets"]), rec_codes=len(v["rec_codes"]),
                       lig_codes=len({x[0] for x in v["lig_pairs"]}), lines=v["n_lines"])
               for k, v in folds.items()},
        train_pockets=len(train_pockets), test_pockets=len(test_pockets),
        entry_train_rec=cnt("entry_in_train_rec"),
        entry_test_rec=cnt("entry_in_test_rec"),
        entry_train_lig=cnt("entry_in_train_lig"),
        entry_test_lig=cnt("entry_in_test_lig"),
        family_train=cnt("family_in_train"),
        family_test=cnt("family_in_test"),
        n=len(rows),
    )
    (AUD / "types_audit.json").write_text(
        json.dumps(dict(summary=summary, per_case=rows), indent=1))

    print("\n=== E2 405 vs CrossDocked2020 v1.3 types ===")
    for k, v in summary.items():
        if not isinstance(v, dict):
            print(f"{k:<20}{v}")
    print("\n--- cases with any overlap ---")
    for cid, r in sorted(rows.items()):
        if (r["entry_in_train_rec"] or r["entry_in_test_rec"] or r["entry_in_train_lig"]
                or r["entry_in_test_lig"] or r["family_in_train"] or r["family_in_test"]):
            print(f"{cid:<28} {r['code']} fam={','.join(r['families'])[:40]:<42} "
                  f"rec[train={int(r['entry_in_train_rec'])},test={int(r['entry_in_test_rec'])}] "
                  f"lig[train={int(r['entry_in_train_lig'])},test={int(r['entry_in_test_lig'])}] "
                  f"family[train={len(r['family_in_train'])},test={len(r['family_in_test'])}]")


if __name__ == "__main__":
    main()
