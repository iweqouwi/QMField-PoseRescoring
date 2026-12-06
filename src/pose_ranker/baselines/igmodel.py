"""IGModel scorer — CPU graph network over pocket + complex graphs.

IGModel predicts two heads per pose: an RMSD (lower is better) and a pKd (higher
is better).  Only the RMSD head is used in the reported comparison, exactly as in
:mod:`pose_ranker.baselines.registry`; the pKd head is kept as a secondary check
because a method that ranks poses well by one head and not the other deserves
suspicion.

Environment
-----------
IGModel needs DGL, which is not in the project's main interpreter.  It runs in a
dedicated environment (``POSE_RANKER_IGMODEL_PYTHON``, ``dgl 2.2.1``,
``torch 2.2.0``) and is therefore invoked as a subprocess rather than imported —
importing torch 2.2 into a process that already holds torch 2.9 is not something
to rely on.

The DGL ``graphbolt`` C++ extension is missing from that wheel, so the adapter
stubs the module before importing DGL.  Nothing here uses graphbolt; the stub
exists only to let ``import dgl`` succeed.

Protocol notes
--------------
* Receptor sanitisation keeps one altloc per atom, drops ``HETATM``, and keeps
  only residues that still have a CA — the same rule the E2 round used, so the
  two benchmarks are scored by identical code.
* The pocket comes from the reference ligand, so the definition is model-free.
* Poses are read from the SDF in frozen order; the pose id is carried through
  explicitly and never inferred from position.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

from . import paths as base_paths
from .. import paths as ranker_paths

#: IGModel checkout + its interpreter (third-party; not shipped)
IGMODEL = Path(os.environ.get('POSE_RANKER_IGMODEL',
                              ranker_paths.ROOT / 'external/IGModel'))
IGMODEL_PYTHON = Path(os.environ.get('POSE_RANKER_IGMODEL_PYTHON',
                                     ranker_paths.ROOT / 'external/igmodel-env/bin/python'))
CHECKPOINT = IGMODEL / 'models/saved_model.pth'


def available() -> tuple[bool, str]:
    """Whether a fresh IGModel run is possible, and why not if it is not."""
    if not IGMODEL.is_dir():
        return False, f'IGModel checkout missing: {IGMODEL}'
    if not (IGMODEL / 'scripts/scoring.py').is_file():
        return False, 'IGModel scripts/ incomplete'
    if not CHECKPOINT.is_file():
        return False, f'official checkpoint missing: {CHECKPOINT}'
    if not IGMODEL_PYTHON.is_file():
        return False, f'igmodel interpreter missing: {IGMODEL_PYTHON}'
    return True, 'ready'


# --------------------------------------------------------------------------- #
# worker: runs inside the igmodel interpreter
# --------------------------------------------------------------------------- #
WORKER = r'''
"""Score one CASF target with IGModel.  Executed by the igmodel interpreter."""
import json, os, sys, types, traceback, time
warnings_filter = None
case_json, out_json, ig_root = sys.argv[1], sys.argv[2], sys.argv[3]

os.environ["DGLBACKEND"] = "pytorch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# dgl 2.2.1 ships graphbolt as an optional C++ extension that this wheel lacks.
# Nothing below uses it, so a stub module is enough to let `import dgl` succeed.
sys.modules["dgl.graphbolt"] = types.ModuleType("dgl.graphbolt")
sys.path[:0] = [os.path.join(ig_root, "scripts")]

import numpy as np
import torch
import dgl
torch.set_num_threads(1)
if hasattr(torch, "set_interop_threads"):    # absent in torch 2.2 builds
    torch.set_interop_threads(1)

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import scoring as sc
from scoring import MyDataset
from load_receptor import ReceptorFile
from pocket_features import PocketFeatures
from cplx_graph import ComplexGraph
from ligand_features import LigandFeature
from utils import run_an_eval_epoch
from dgl.dataloading import GraphDataLoader


def sanitize_pdb(src, dst):
    """One altloc per atom, no HETATM, only residues that still have a CA."""
    groups, order = {}, []
    for line in open(src).read().splitlines(True):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        key = (line[21:22], line[22:26], line[26:27], line[17:20])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(line)
    kept, dropped = [], 0
    for key in order:
        chosen = {}
        for line in groups[key]:
            atom, alt = line[12:16].strip(), line[16:17]
            if atom not in chosen or alt in ("", " ", "A"):
                chosen[atom] = line
        block = [chosen[a] for a in sorted(chosen)]
        if not any(l[12:16].strip() == "CA" for l in block):
            dropped += 1
            continue
        kept.extend(block)
    open(dst, "w").write("".join(kept) + "END\n")
    return dst, dropped


def split_sdf(path):
    mols = []
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    for mol in supplier:
        if mol is not None:
            mols.append(mol)
    return mols


def main():
    case = json.loads(open(case_json).read())
    result = dict(case_id=case["case_id"], cohort=case.get("cohort", "casf_l2"),
                  pose_ids=case["pose_ids"], ok=False, model="IGModel",
                  checkpoint=os.path.join(ig_root, "models/saved_model.pth"),
                  started_utc=time.strftime("%FT%TZ", time.gmtime()))
    started = time.time()
    try:
        work = os.path.join(ig_root, "tmp_igmodel_work",
                            "w%d" % os.getpid())
        os.makedirs(work, exist_ok=True)
        san = os.path.join(work, case["case_id"] + ".pdb")
        if not os.path.exists(san):
            sanitize_pdb(case["protein"], san)
        ref = case["reference_ligand"]
        rec = ReceptorFile(rec_fpath=san, ref_lig_fpath=ref, temp_dpath=work)
        rec.ref_lig_fpath = ref
        rec.clip_rec()
        rec.define_pocket()
        pg = PocketFeatures(rec, pock_center=rec.pock_center).pock_to_graph()
        pg = dgl.add_self_loop(pg)
        poses = split_sdf(case["ligands"])
        assert len(poses) == len(case["pose_ids"]), (len(poses), len(case["pose_ids"]))
        graphs = []
        for mol in poses:
            lig = LigandFeature(mol=mol)
            lig.lig_to_graph()
            graphs.append(ComplexGraph(rec, lig).get_cplx_graph())
        ds = MyDataset([pg] * len(graphs), graphs)
        loader = GraphDataLoader(ds, batch_size=32, shuffle=False)
        model = torch.load(result["checkpoint"], map_location="cpu",
                           weights_only=False)
        model.eval()
        pred_rmsd, pred_pkd = run_an_eval_epoch(model, loader, device="cpu")
        pred_rmsd = np.asarray(pred_rmsd).ravel()
        pred_pkd = np.asarray(pred_pkd).ravel()
        assert len(pred_rmsd) == len(poses)
        result.update(ok=True, scores={"IGModel_rmsd": pred_rmsd.tolist(),
                                       "IGModel_pkd": pred_pkd.tolist()})
    except Exception:
        result.update(error=traceback.format_exc()[-3000:])
    result["seconds"] = round(time.time() - started, 2)
    open(out_json, "w").write(json.dumps(result, indent=1))


main()
'''


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _worker_path() -> Path:
    target = base_paths.COHORT_ROOT['casf_l2'] / '_igmodel_worker.py'
    target.parent.mkdir(parents=True, exist_ok=True)
    current = target.read_text() if target.is_file() else ''
    if current != WORKER:
        target.write_text(WORKER)
    return target


def score_target(case: dict, out_dir: Path, timeout: int = 3600) -> str:
    """Score one target; a cached ``OK`` result short-circuits."""
    out_json = out_dir / f"{case['case_id']}.json"
    if out_json.is_file():
        try:
            if json.loads(out_json.read_text()).get('ok'):
                return 'cached'
        except ValueError:
            pass
        out_json.unlink()

    work = out_dir / '_work'
    work.mkdir(parents=True, exist_ok=True)
    request = work / f"{case['case_id']}.request.json"
    request.write_text(json.dumps(case))

    env = dict(os.environ)
    env.pop('PYTHONPATH', None)                 # keep the two torch stacks apart
    env['CUDA_VISIBLE_DEVICES'] = ''
    completed = subprocess.run(
        [str(IGMODEL_PYTHON), str(_worker_path()), str(request), str(out_json),
         str(IGMODEL)],
        capture_output=True, text=True, env=env, timeout=timeout)
    request.unlink(missing_ok=True)
    if not out_json.is_file():
        out_json.write_text(json.dumps(dict(
            case_id=case['case_id'], ok=False, status='FAILED',
            stderr=(completed.stderr or '')[-2000:]), indent=1))
        return 'FAILED'
    return 'OK' if json.loads(out_json.read_text()).get('ok') else 'FAILED'


def score_cohort(cohort: str = 'casf_l2', workers: int = 6,
                 limit: int | None = None) -> dict:
    """Score every target of a cohort, one subprocess per target."""
    from concurrent.futures import ThreadPoolExecutor

    ready, why = available()
    if not ready:
        raise RuntimeError(f'IGModel cannot be re-run: {why}')
    from . import casf_inputs
    bundle = casf_inputs.load(cohort)
    out_dir = base_paths.cache_family(cohort, 'igmodel')
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = bundle['cases'][:limit or None]

    counts = {'OK': 0, 'cached': 0, 'FAILED': 0}
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_target, case, out_dir): case['case_id']
                   for case in cases}
        for index, (future, case_id) in enumerate(futures.items(), 1):
            try:
                state = future.result()
            except Exception as exc:            # noqa: BLE001 - collect
                state = 'FAILED'
                failures.append((case_id, f'{type(exc).__name__}: {exc}'))
            counts[state] = counts.get(state, 0) + 1
            if index % 10 == 0:
                print(f'igmodel {index}/{len(cases)} {counts}', flush=True)
    print(json.dumps(dict(cohort=cohort, **counts, failures=failures[:5]), indent=1))
    return dict(cohort=cohort, **counts, failures=failures)
