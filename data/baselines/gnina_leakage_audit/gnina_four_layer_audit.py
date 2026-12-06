"""Four-layer isolation audit of the E2 405 cohort against GNINA's training data.

The project certifies E2 with four orthogonal layers (`e2_isolation.py`):

  L1 corpus    : PDB entry absent from the reference corpus
  L2 receptor  : no shared MMseqs2 40%-identity / 80%-coverage chain match
  L3 scaffold  : Bemis-Murcko scaffold absent from the reference ligands
  L4 analogue  : max ECFP4 (r=2, 2048 bit) Tanimoto to every reference ligand < 0.40

That certificate was computed against **our own development pool** plus
"PDBbind v2020 general".  GNINA 1.3's default ensemble is trained on
**CrossDocked2020 v1.3**, which is built from Pocketome, not from PDBbind, so
L1 does not cover it.  This script re-runs the *same four layers* with
CrossDocked2020's **training side** as the reference corpus.

Reference corpus (train side = union of `train0/1/2`, since the three default
ensemble members were trained on different CCV folds):

  * L1 reference  : every receptor PDB code and every ligand PDB code
  * L2 reference  : the UniProt sequence of every CrossDocked pocket
                    (pockets are UniProt-defined; using the canonical sequence
                    instead of each crystal chain is the only deviation, and it
                    is the conservative choice — it can only *find more* hits)
  * L3/L4 reference: every ligand CCD id of the training side, SMILES from RCSB

E2 side: receptor chain sequences from `receptor.pdbqt`, ligand SMILES from
`ligand_ref.sdf`.  No RMSD label is read anywhere in this script.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUD = HERE / "_gnina_audit"
CACHE = AUD / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
TYPES = AUD / "types"
COHORT = HERE / "e2_cohort_lock.json"
MMSEQS = Path("/root/data-tmp/tools/mmseqs/mmseqs/bin/mmseqs")

REC = re.compile(r"^([0-9a-z]{4})_([A-Za-z0-9]+)_rec_")
LIG = re.compile(r"^[0-9a-z]{4}_[A-Za-z0-9]+_rec_([0-9a-z]{4})_([A-Za-z0-9]+)_lig_")
CODE = re.compile(r"^v3_mine_([0-9a-z]{4})_")
ANALOG = 0.40

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O"}


def case_code(cid: str) -> str:
    m = CODE.match(cid)
    return m.group(1) if m else cid.split("_")[2]


# --------------------------------------------------------------------------- #
def corpus() -> dict:
    """Training-side reference sets, cached."""
    out = CACHE / "corpus_train.json"
    if out.exists():
        return json.loads(out.read_text())
    pockets, rec_codes, lig_codes, ccds = set(), set(), set(), set()
    for p in sorted(TYPES.rglob("*.types")):
        if "train" not in p.name:
            continue
        for line in open(p, errors="ignore"):
            f = line.split()
            if len(f) < 5:
                continue
            pocket, _, rfile = f[3].partition("/")
            pockets.add(pocket)
            m = REC.match(rfile)
            if m:
                rec_codes.add(m.group(1))
            m2 = LIG.match(f[4].partition("/")[2])
            if m2:
                lig_codes.add(m2.group(1))
                ccds.add(m2.group(2).lower())
    d = dict(pockets=sorted(pockets), rec_codes=sorted(rec_codes),
             lig_codes=sorted(lig_codes), ccds=sorted(ccds))
    out.write_text(json.dumps(d))
    print(f"corpus: pockets={len(pockets)} rec_codes={len(rec_codes)} "
          f"lig_codes={len(lig_codes)} ccd={len(ccds)}", flush=True)
    return d


def pocket_sequences(pockets: list[str]) -> dict:
    """pocket name -> UniProt sequence (canonical), fetched by entry name."""
    out = CACHE / "pocket_sequences.json"
    have = json.loads(out.read_text()) if out.exists() else {}
    names = sorted({"_".join(p.split("_")[:2]) for p in pockets} - set(have))
    for i in range(0, len(names), 25):
        part = names[i:i + 25]
        q = urllib.parse.quote(" OR ".join(f"id:{n}" for n in part))
        url = (f"https://rest.uniprot.org/uniprotkb/search?query={q}"
               f"&fields=id,sequence&format=tsv&size=500")
        txt = ""
        for k in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    txt = r.read().decode()
                if txt.strip():
                    break
            except Exception:                                # noqa: BLE001
                pass
        for line in txt.splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 2:
                have[f[0]] = f[1]
        print(f"  uniprot seq {min(i+25, len(names))}/{len(names)}", flush=True)
    out.write_text(json.dumps(have))
    return have


def ccd_smiles(ccds: list[str]) -> dict:
    """CCD id -> isomeric SMILES via the RCSB chemical-component API."""
    out = CACHE / "ccd_smiles.json"
    have = json.loads(out.read_text()) if out.exists() else {}
    todo = [c.upper() for c in ccds if c.upper() not in have]
    q = """query($ids:[String!]!){ chem_comps(comp_ids:$ids){
             chem_comp{ id }
             rcsb_chem_comp_descriptor{ SMILES } } }"""
    for i in range(0, len(todo), 100):
        part = todo[i:i + 100]
        body = json.dumps({"query": q, "variables": {"ids": part}}).encode()
        d = {}
        for k in range(4):
            try:
                req = urllib.request.Request("https://data.rcsb.org/graphql", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                break
            except Exception:                                # noqa: BLE001
                pass
        for e in (d.get("data") or {}).get("chem_comps") or []:
            cid = (e.get("chem_comp") or {}).get("id")
            smi = (e.get("rcsb_chem_comp_descriptor") or {}).get("SMILES")
            if cid:
                have[cid] = smi or ""
        if (i // 100) % 20 == 0:
            print(f"  ccd {min(i+100, len(todo))}/{len(todo)}", flush=True)
    out.write_text(json.dumps(have))
    return have


# --------------------------------------------------------------------------- #
def e2_side(members: list[str]) -> dict:
    """case -> {code, chains: {chain: seq}, smiles}"""
    sys.path.insert(0, str(Path("/root/data-tmp/Project/downstream_pose")
                          / "manuscript/current_round_analysis/module_F/code"))
    from fw_common import case_dir
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    out = {}
    for cid in members:
        d = case_dir(cid)
        res = defaultdict(dict)
        with open(d / "receptor.pdbqt", errors="ignore") as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                rn = line[17:20].strip().upper()
                if rn not in AA3:
                    continue
                ch = line[21:22].strip() or "_"
                key = (line[22:26].strip(), line[26:27].strip())
                if line[12:16].strip() == "CA" or key not in res[ch]:
                    res[ch][key] = AA3[rn]
        mol = [m for m in Chem.SDMolSupplier(str(d / "ligand_ref.sdf"), sanitize=True)
               if m is not None]
        out[cid] = dict(code=case_code(cid),
                        chains={c: "".join(v.values()) for c, v in res.items()},
                        smiles=Chem.MolToSmiles(mol[0]) if mol else "")
    return out


def fingerprints(smiles: list[str]) -> tuple[list, list]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    fps, scaf = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            fps.append(None)
            scaf.append(None)
            continue
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
        try:
            scaf.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:                                    # noqa: BLE001
            scaf.append(None)
    return fps, scaf


def mmseqs_l2(e2: dict, pocket_seq: dict) -> dict:
    """case -> list of (pocket_uniprot, identity, coverage) at 40% / 80%."""
    work = CACHE / "mmseqs"
    work.mkdir(exist_ok=True)
    qf, tf = work / "e2.fasta", work / "cd.fasta"
    with qf.open("w") as fh:
        for cid, r in e2.items():
            for ch, seq in r["chains"].items():
                fh.write(f">{cid}::{ch}\n{seq}\n")
    with tf.open("w") as fh:
        for name, seq in pocket_seq.items():
            if seq:
                fh.write(f">{name}\n{seq}\n")
    pre = work / "hit"
    for f in work.glob("hit*"):
        f.unlink()
    cmd = [str(MMSEQS), "easy-search", str(qf), str(tf), str(pre), str(work / "tmp"),
           "--min-seq-id", "0.40", "-c", "0.80", "--cov-mode", "0",
           "--format-output", "query,target,fident,qcov,tcov", "-s", "7.5",
           "--threads", "32", "-v", "1"]
    subprocess.run(cmd, check=True, capture_output=True)
    hits = defaultdict(list)
    for line in pre.read_text().splitlines():
        q, t, fid, qcov, tcov = line.split("\t")
        hits[q.split("::")[0]].append((t, float(fid), float(qcov)))
    return dict(hits)


# --------------------------------------------------------------------------- #
def main() -> None:
    members = json.loads(COHORT.read_text())["members_primary"]
    ref = corpus()
    print("fetching pocket sequences / ligand SMILES ...", flush=True)
    pseq = pocket_sequences(ref["pockets"])
    smi = ccd_smiles(ref["ccds"])

    print("building reference fingerprints ...", flush=True)
    ref_smiles = [smi.get(c.upper(), "") for c in ref["ccds"]]
    ref_fps, ref_scaf = fingerprints(ref_smiles)
    ref_fps = [f for f in ref_fps if f is not None]
    ref_scaf = {s for s in ref_scaf if s}
    print(f"reference: {len(ref_fps)} fps, {len(ref_scaf)} scaffolds", flush=True)

    e2 = e2_side(members)
    l2hits = mmseqs_l2(e2, pseq)

    from rdkit import DataStructs
    rows = {}
    rec_set = set(ref["rec_codes"])
    lig_set = set(ref["lig_codes"])
    for cid, r in e2.items():
        fp, scaf = fingerprints([r["smiles"]])
        fp, scaf = fp[0], scaf[0]
        tmax = (max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
                if fp is not None and ref_fps else 0.0)
        rows[cid] = dict(
            code=r["code"],
            L1_entry=(r["code"] in rec_set or r["code"] in lig_set),
            L1_as_receptor=r["code"] in rec_set,
            L1_as_ligand=r["code"] in lig_set,
            L2_receptor=bool(l2hits.get(cid)),
            L2_best=sorted(l2hits.get(cid, []), key=lambda x: -x[1])[:3],
            L3_scaffold=bool(scaf and scaf in ref_scaf),
            L4_tanimoto=round(float(tmax), 4),
            L4_analogue=bool(tmax >= ANALOG),
        )
        rows[cid]["any_layer"] = any(rows[cid][k] for k in
                                     ("L1_entry", "L2_receptor", "L3_scaffold", "L4_analogue"))

    def n(key):
        return sum(1 for v in rows.values() if v[key])

    summary = dict(n=len(rows),
                   L1_entry=n("L1_entry"), L1_as_receptor=n("L1_as_receptor"),
                   L1_as_ligand=n("L1_as_ligand"), L2_receptor=n("L2_receptor"),
                   L3_scaffold=n("L3_scaffold"), L4_analogue=n("L4_analogue"),
                   any_layer=n("any_layer"),
                   reference=dict(pockets=len(ref["pockets"]), rec_codes=len(rec_set),
                                  lig_codes=len(lig_set), ccd=len(ref["ccds"]),
                                  fingerprints=len(ref_fps), scaffolds=len(ref_scaf),
                                  pocket_sequences=len(pseq)),
                   tanimoto_quantiles=dict(
                       p50=round(float(np.percentile([v["L4_tanimoto"] for v in rows.values()], 50)), 3),
                       p90=round(float(np.percentile([v["L4_tanimoto"] for v in rows.values()], 90)), 3),
                       p99=round(float(np.percentile([v["L4_tanimoto"] for v in rows.values()], 99)), 3),
                       max=round(float(max(v["L4_tanimoto"] for v in rows.values())), 3)))
    (AUD / "four_layer_audit.json").write_text(
        json.dumps(dict(summary=summary, per_case=rows), indent=1))

    print("\n=== E2 405 vs CrossDocked2020 v1.3 TRAIN side (project's four layers) ===")
    for k in ("n", "L1_entry", "L1_as_receptor", "L1_as_ligand", "L2_receptor",
              "L3_scaffold", "L4_analogue", "any_layer"):
        print(f"{k:<18}{summary[k]:>5}   ({100*summary[k]/summary['n']:.1f}%)")
    print("tanimoto", summary["tanimoto_quantiles"])
    print("reference", summary["reference"])


if __name__ == "__main__":
    main()
