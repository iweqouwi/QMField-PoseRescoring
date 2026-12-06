"""Sensitivity of the GNINA comparison to CrossDocked2020 overlap.

Reads the frozen E2 GNINA scores (`eval_e2/scores/gnina/*.json`) and the frozen
`slim` arm predictions, and recomputes Top-1 on subsets defined by the leakage
audit:

  all 405                  -> the published comparison
  minus exact-entry hits   -> 405 - cases whose own PDB entry is in
                              CrossDocked2020's training side
  minus family hits        -> 405 - cases whose receptor UniProt is a
                              CrossDocked2020 pocket

If GNINA's lead over `VQ_L3` survives both subsets, the baseline is not being
carried by training-set overlap.  Labels are read here only, after the audit
membership was fixed by chemistry/identity alone.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import e2_arms as A
import eval_e2 as E

HERE = Path(__file__).resolve().parent
AUD = HERE / "_gnina_audit"
COHORT = HERE / "e2_cohort_lock.json"
PRED = HERE / "eval_e2_slim" / "predictions.json"


def main() -> None:
    audit = json.loads((AUD / "four_layer_audit.json").read_text())
    per = audit["per_case"]
    members = json.loads(COHORT.read_text())["members_primary"]
    doc = json.loads(PRED.read_bytes())
    assert doc["members"] == members

    blk = A.Blocks(prefix="e2")
    y = blk.y[[blk.pos[c] for c in members]]
    clusters = {r["case_id"]: r["cluster"]
                for r in csv.DictReader(open(HERE / "e2_candidates.csv"))}
    groups = [clusters[c] for c in members]

    # GNINA per-case Top-1 hit on the identical 20-candidate pool
    base = E.load_baselines(members)
    gnina = np.zeros(len(members), int)
    for i, c in enumerate(members):
        m = base.get(c, {}).get("gnina")
        if not m or len(m) != 20:
            continue
        sc = np.array([m[p] for p in E._pose_order(c)], float)
        gnina[i] = int(y[i][int(np.argmax(sc))] <= 2.0)

    hit = {}
    for arm in ("VQ_L3", "Vina"):
        s = np.asarray(doc["scores"][arm], float)
        hit[arm] = (y[np.arange(len(y)), s.argmax(1)] <= 2.0).astype(int)
    hit["GNINA"] = gnina

    def sel(key):
        return {c for c, r in per.items() if r[key]}

    exact = sel("L1_entry")
    l2 = sel("L2_receptor")
    l3 = sel("L3_scaffold")
    l4 = sel("L4_analogue")
    anyl = sel("any_layer")
    subsets = {
        "all405": set(members),
        "minus_L1": set(members) - exact,
        "minus_L2": set(members) - l2,
        "minus_L3": set(members) - l3,
        "minus_L4": set(members) - l4,
        "minus_any_layer": set(members) - anyl,
    }

    out = {}
    for name, keep in subsets.items():
        idx = [i for i, c in enumerate(members) if c in keep]
        sub_groups = [groups[i] for i in idx]
        row = {"n": len(idx), "clusters": len(set(sub_groups)), "metrics": {}}
        for k, v in hit.items():
            row["metrics"][k] = dict(top1=int(v[idx].sum()),
                                     pct=round(100 * float(v[idx].mean()), 2),
                                     macro=round(A.macro_by_group(v[idx], sub_groups), 2))
        d = defaultdict(lambda: [0, 0])
        for i in idx:
            d[groups[i]][0] += int(hit["GNINA"][i]) - int(hit["VQ_L3"][i])
            d[groups[i]][1] += 1
        obs, lo, hi, p = A.cluster_bootstrap(d)
        row["contrast_GNINA_minus_VQ_L3"] = dict(
            delta_pp=round(obs, 2), ci95=[round(lo, 2), round(hi, 2)], p=p)
        d2 = defaultdict(lambda: [0, 0])
        for i in idx:
            d2[groups[i]][0] += int(hit["VQ_L3"][i]) - int(hit["Vina"][i])
            d2[groups[i]][1] += 1
        obs2, lo2, hi2, p2 = A.cluster_bootstrap(d2)
        row["contrast_VQ_L3_minus_Vina"] = dict(
            delta_pp=round(obs2, 2), ci95=[round(lo2, 2), round(hi2, 2)], p=p2)
        out[name] = row

    (AUD / "sensitivity.json").write_text(json.dumps(
        dict(subsets=out, L1_members=sorted(exact), L2_members=sorted(l2),
             L3_members=sorted(l3), L4_members=sorted(l4),
             any_layer_members=sorted(anyl)), indent=1))

    print(f"{'subset':<14}{'n':>5}{'GNINA':>8}{'VQ_L3':>8}{'Vina':>8}"
          f"{'GNINA-VQ_L3':>13}{'p':>9}")
    for name, r in out.items():
        m = r["metrics"]
        c = r["contrast_GNINA_minus_VQ_L3"]
        print(f"{name:<14}{r['n']:>5}{m['GNINA']['pct']:>8.2f}{m['VQ_L3']['pct']:>8.2f}"
              f"{m['Vina']['pct']:>8.2f}{c['delta_pp']:>+13.2f}{c['p']:>9.4g}")
    print()
    for name, r in out.items():
        c = r["contrast_VQ_L3_minus_Vina"]
        print(f"{name:<14} VQ_L3 - Vina {c['delta_pp']:>+6.2f} pp "
              f"[{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}] p={c['p']:.4g}")


if __name__ == "__main__":
    main()
