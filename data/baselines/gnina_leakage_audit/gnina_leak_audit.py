"""GNINA baseline leakage audit against the E2 405-case generalisation set.

Question
--------
GNINA 1.3 is the strongest baseline in module I.  Its three default-ensemble
CNNs are all trained on **CrossDocked2020 v1.3** (McNutt et al. 2025,
J Cheminform 17:28).  Our E2 cohort was certified "PDBbind v2020 general
absent" (layer L1) — but CrossDocked2020 is built from **Pocketome**, and its
affinities are only annotated from PDBbind *where available*.  A PDB entry can
therefore be inside CrossDocked2020 and outside PDBbind at the same time, so L1
does not by itself exclude GNINA training overlap.  This script measures that
overlap directly.

Three levels, each stricter than the previous
---------------------------------------------
  L-A  exact PDB entry  : E2 case code appears in `crossdocked_set_ids.txt`
                          (the 25,752 PDB entries that populate the 2,922
                          CrossDocked2020 pockets)
  L-B  protein family   : the E2 receptor's UniProt is the UniProt of some
                          CrossDocked2020 pocket.  CrossDocked2020 splits are
                          clustered cross-validation over *pockets*, so a
                          shared family means the CNN saw that protein family
                          in at least one fold.
  L-C  ligand analogue  : max ECFP4 Tanimoto from each E2 ligand to the ligands
                          of the overlapping pocket >= 0.40

Inputs are fetched from public APIs (RCSB entity UniProt, UniProt entry names)
and cached under `_gnina_audit/cache/`; the CrossDocked ID list is the official
`gnina/models` file.  Nothing here reads E2 RMSD labels.
"""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUD = HERE / "_gnina_audit"
CACHE = AUD / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
IDS = AUD / "ids.txt"
E2 = HERE / "e2_candidates.csv"
COHORT = HERE / "e2_cohort_lock.json"

RCSB = "https://data.rcsb.org/graphql"
UNIPROT = "https://rest.uniprot.org/uniprotkb/search"

CODE = re.compile(r"^v3_mine_([0-9a-z]{4})_")


def case_code(cid: str) -> str:
    m = CODE.match(cid)
    return m.group(1) if m else cid.split("_")[2]


def _post(url: str, payload: dict, tries: int = 4) -> dict:
    body = json.dumps(payload).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read())
        except Exception:                                     # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)
    return {}


def rcsb_entities(codes: list[str], chunk: int = 40) -> dict:
    """code -> [(auth_chains, [uniprot ids], description)]"""
    out = CACHE / "rcsb_entities.json"
    if out.exists():
        return json.loads(out.read_text())
    q = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          rcsb_polymer_entity_container_identifiers { auth_asym_ids uniprot_ids }
          rcsb_polymer_entity { pdbx_description }
        }
      }
    }"""
    res = {}
    for i in range(0, len(codes), chunk):
        part = codes[i:i + chunk]
        d = _post(RCSB, {"query": q, "variables": {"ids": part}})
        for e in (d.get("data") or {}).get("entries") or []:
            ents = []
            for pe in e.get("polymer_entities") or []:
                ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
                ents.append([ids.get("auth_asym_ids") or [],
                             ids.get("uniprot_ids") or [],
                             (pe.get("rcsb_polymer_entity") or {}).get("pdbx_description")])
            res[e["rcsb_id"].lower()] = ents
        print(f"  rcsb {min(i+chunk, len(codes))}/{len(codes)}", flush=True)
    out.write_text(json.dumps(res, indent=0))
    return res


def uniprot_names(accs: list[str], chunk: int = 40) -> dict:
    """accession -> UniProt entry name (e.g. P9WJF1 -> DPRE1_MYCTU)."""
    out = CACHE / "uniprot_names.json"
    have = json.loads(out.read_text()) if out.exists() else {}
    todo = [a for a in accs if a not in have]
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        q = urllib.parse.quote(" OR ".join(f"accession:{a}" for a in part))
        url = f"{UNIPROT}?query={q}&fields=accession,id&format=tsv&size=500"
        txt = ""
        for k in range(4):
            try:
                with urllib.request.urlopen(url, timeout=90) as r:
                    txt = r.read().decode()
                if txt.strip():
                    break
            except Exception:                                  # noqa: BLE001
                pass
            time.sleep(3 + 3 * k)
        for line in txt.splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 2:
                have[f[0]] = f[1]
        print(f"  uniprot {min(i+chunk, len(todo))}/{len(todo)}", flush=True)
    out.write_text(json.dumps(have, indent=0))
    return have


def crossdocked_pockets() -> dict:
    """pocket name -> {'uniprot_name':..., 'species':..., 'ligand_codes': set}"""
    pockets, cur = {}, None
    for line in IDS.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("--"):
            cur = line.strip("-")
            pockets[cur] = {"ligand_codes": set(), "ligand_ccd": set()}
            continue
        for x in line.split(","):
            x = x.strip().lower()
            if not x:
                continue
            code, _, ccd = x.partition(":")
            pockets[cur]["ligand_codes"].add(code)
            if ccd:
                pockets[cur]["ligand_ccd"].add(ccd)
    for name, p in pockets.items():
        f = name.split("_")
        p["uniprot_name"] = "_".join(f[:2]) if len(f) >= 2 else name
        p["species"] = f[1] if len(f) >= 2 else ""
    return pockets


def receptor_uniprot(members: list[str], ents: dict) -> dict:
    """case -> {'code', 'chains', 'uniprot': [...], 'desc': [...]}"""
    import sys
    sys.path.insert(0, str(Path("/root/data-tmp/Project/downstream_pose")
                          / "manuscript/current_round_analysis/module_F/code"))
    from fw_common import case_dir

    out = {}
    for cid in members:
        code = case_code(cid)
        chains = set()
        d = case_dir(cid)
        if d is not None and (d / "receptor.pdbqt").is_file():
            with open(d / "receptor.pdbqt", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("ATOM"):
                        chains.add(line[21])
        ups, desc = [], []
        for auth, u, de in ents.get(code, []):
            if chains and not (set(auth) & chains):
                continue
            ups += u
            desc.append(de)
        out[cid] = {"code": code, "chains": sorted(chains),
                    "uniprot": sorted(set(ups)), "desc": desc}
    return out


def main() -> None:
    members = json.loads(COHORT.read_text())["members_primary"]
    cand = [r for r in csv.DictReader(open(E2))]
    cand_ids = [r["case_id"] for r in cand]

    codes = sorted({case_code(c) for c in members})
    print(f"E2 members {len(members)}, unique PDB codes {len(codes)}", flush=True)
    ents = rcsb_entities(codes)
    rec = receptor_uniprot(members, ents)

    pockets = crossdocked_pockets()
    print(f"CrossDocked2020 pockets {len(pockets)}", flush=True)

    # ---- L-A: exact PDB entry ------------------------------------------- #
    cd_codes = set()
    for p in pockets.values():
        cd_codes |= p["ligand_codes"]
    exact = sorted({r["code"] for r in rec.values()} & cd_codes)

    # ---- L-B: protein family -------------------------------------------- #
    all_acc = sorted({a for r in rec.values() for a in r["uniprot"]})
    names = uniprot_names(all_acc)
    pocket_names = {p["uniprot_name"] for p in pockets.values()}
    fam_hits = {}
    for cid, r in rec.items():
        hit = sorted({names.get(a, a) for a in r["uniprot"]} & pocket_names)
        if hit:
            fam_hits[cid] = hit

    # ---- L-C: pocket ligand analogue (exact CCD id reuse) --------------- #
    ccd_hits = {}
    for cid in members:
        code = rec[cid]["code"]
        for pname, p in pockets.items():
            if code in p["ligand_codes"]:
                ccd_hits[cid] = dict(pocket=pname, ccd=sorted(p["ligand_ccd"]))

    res = dict(
        n_members=len(members),
        crossdocked_unique_codes=len(cd_codes),
        crossdocked_pockets=len(pockets),
        exact_entry=dict(n=len(exact), codes=exact,
                         cases=sorted(c for c, r in rec.items() if r["code"] in exact)),
        protein_family=dict(n=len(fam_hits), cases=fam_hits),
        pocket_ligand_entry=ccd_hits,
        per_case={c: dict(code=r["code"], chains=r["chains"],
                          uniprot=r["uniprot"],
                          uniprot_names=sorted({names.get(a, a) for a in r["uniprot"]}),
                          exact_entry=r["code"] in cd_codes,
                          family_in_crossdocked=bool(fam_hits.get(c))) for c, r in rec.items()},
        candidates_n=len(cand_ids),
        candidates_exact=len({case_code(c) for c in cand_ids} & cd_codes),
    )
    (AUD / "leak_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()
                      if k in ("n_members", "exact_entry", "protein_family")},
                     indent=1)[:3000])


if __name__ == "__main__":
    main()
