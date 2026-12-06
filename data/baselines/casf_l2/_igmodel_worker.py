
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
