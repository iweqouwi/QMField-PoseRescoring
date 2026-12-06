"""Rebuild the CASF L2 input bundle that the frozen predictions were scored on.

Why this exists
---------------
The CASF candidate coordinates lived in a round directory that has since been
removed, so for one round the CASF table could only show baselines whose scores
had been frozen before the deletion.  That left three methods missing compared
with E2 — which is not a scientific difference, just a lost cache.

Everything needed to rebuild it is still on disk:

``official decoys``
    ``CASF2016_full/decoys_docking/<code>_decoys.mol2`` — one MOL2 block per
    decoy, named exactly like the frozen ``pose_id``.
``RMSD labels``
    the same ``<code>_rmsd.dat`` files, which reproduce the locked values.
``receptor``
    ``CASF2016_full/coreset/<code>/<code>_protein.pdb`` (clean, standard
    residues, no HETATM).
``reference ligand``
    ``<code>_ligand.sdf``.

The candidate set is **not** re-chosen: this module reads the frozen
``casf_metadata.json`` pose order and extracts exactly those poses, so a
reconstructed baseline scores the same 20 conformations our model did.  Re-choosing
the top-20 would silently define a different benchmark.

Receptor PDBQT
--------------
DeepRMSD's parser reads AutoDock atom types from columns 77-79, so it needs a
PDBQT rather than a PDB.  :func:`write_receptor_pdbqt` uses Open Babel's
receptor mode, which is the same preparation the project's own docking pipeline
starts from; the atom typing therefore matches what the decoys were docked
against.
"""
from __future__ import annotations

import json
import re
import subprocess
import warnings
from pathlib import Path

from . import paths as base_paths
from .. import paths as ranker_paths

#: upstream CASF tree (official decoys + coreset); not shipped
CASF_ROOT = Path(os.environ.get('POSE_RANKER_CASF2016',
                                ranker_paths.ROOT / 'external/CASF2016_full'))
DECOYS = CASF_ROOT / 'decoys_docking'
CORESET = CASF_ROOT / 'coreset'

#: Open Babel used for receptor PDBQT preparation (``PATH`` by default)
OBABEL = Path(os.environ.get('POSE_RANKER_OBABEL', 'obabel'))

_MOL2_MOLECULE = '@<TRIPOS>MOLECULE'


# --------------------------------------------------------------------------- #
# frozen candidate set
# --------------------------------------------------------------------------- #
def pose_order() -> dict[str, list[str]]:
    """``target -> frozen pose ids`` for the 285 L2 targets."""
    meta = json.loads((ranker_paths.QUANTUM_EVIDENCE / 'casf_metadata.json').read_text())
    return {row['case_id']: list(row['pose_ids'])
            for row in meta if row['condition'] == 'L2'}


def rmsd_labels() -> dict[str, dict[str, float]]:
    """``target -> pose_id -> official RMSD``, from the decoy ``*_rmsd.dat`` files.

    Cross-checked against the locked pools by :func:`verify_labels`; the two
    must agree or the reconstruction is not the frozen benchmark.
    """
    out = {}
    for target in pose_order():
        path = DECOYS / f'{target}_rmsd.dat'
        if not path.is_file():
            continue
        table = {}
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 2 or parts[0].startswith('#'):
                continue
            try:
                table[parts[0]] = float(parts[1])
            except ValueError:
                continue
        out[target] = table
    return out


def verify_labels(tolerance: float = 1e-6) -> dict:
    """Confirm the decoy files reproduce the locked RMSD values exactly."""
    official = rmsd_labels()
    locked, _, ids = _locked_labels()
    mismatched, missing = [], []
    checked = 0
    for target in ids:
        for pose, value in locked[target].items():
            if pose not in official.get(target, {}):
                missing.append((target, pose))
                continue
            checked += 1
            if abs(official[target][pose] - value) > tolerance:
                mismatched.append((target, pose, official[target][pose], value))
    return dict(checked=checked, missing=missing[:20], mismatched=mismatched[:20],
                ok=not mismatched and not missing)


def _locked_labels():
    from .. import casf
    return casf.official_labels()


# --------------------------------------------------------------------------- #
# MOL2 -> RDKit
# --------------------------------------------------------------------------- #
def mol2_blocks(path: Path) -> dict[str, str]:
    """Split a multi-molecule MOL2 into ``name -> block text``."""
    lines = path.read_text(errors='ignore').splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(_MOL2_MOLECULE)]
    blocks = {}
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        name = lines[start + 1].strip() if start + 1 < len(lines) else f'mol{index}'
        blocks[name] = '\n'.join(lines[start:end]) + '\n'
    return blocks


def mol_from_block(block: str):
    """RDKit mol from a MOL2 block, falling back to Open Babel.

    RDKit's MOL2 reader refuses a handful of the official decoys (unusual
    ``N.pl3``/amidine environments in the CSD-derived files).  Open Babel parses
    them and preserves every atom, so the pose is not lost — only the bond
    perception comes from a different reader, which is acceptable because both
    scorers rebuild their own graph features from the RDKit molecule anyway.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromMol2Block(block, sanitize=True, removeHs=False)
    if mol is not None:
        return mol
    mol = Chem.MolFromMol2Block(block, sanitize=False, removeHs=False)
    if mol is not None:
        try:
            Chem.SanitizeMol(mol)
            return mol
        except Exception:                   # noqa: BLE001 - fall through to Open Babel
            pass
    return _mol_from_block_obabel(block)


def _mol_from_block_obabel(block: str):
    """Open Babel MOL2 -> SDF -> RDKit, used only where RDKit gives up."""
    import subprocess
    import tempfile
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    if not OBABEL.is_file():
        return None
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / 'block.mol2'
        target = Path(folder) / 'block.sdf'
        source.write_text(block)
        result = subprocess.run([str(OBABEL), '-imol2', str(source), '-osdf',
                                 '-O', str(target)],
                                capture_output=True, text=True, timeout=120)
        if result.returncode != 0 or not target.is_file():
            return None
        return Chem.MolFromMolFile(str(target), removeHs=False, sanitize=True)


def write_pose_sdf(target: str, pose_ids: list[str], out: Path) -> int:
    """Write the frozen poses of one target as a multi-conformer SDF.

    Order is preserved: ``pose_ids[i]`` becomes the i-th record, which is what
    every scorer in :mod:`pose_ranker.baselines` assumes.
    """
    from rdkit import Chem

    blocks = mol2_blocks(DECOYS / f'{target}_decoys.mol2')
    writer = Chem.SDWriter(str(out))
    written = 0
    for pose in pose_ids:
        block = blocks.get(pose)
        if block is None:
            raise KeyError(f'{target}: pose {pose} absent from the official decoys')
        mol = mol_from_block(block)
        if mol is None:
            raise ValueError(f'{target}: cannot parse decoy {pose}')
        mol.SetProp('_Name', pose)
        writer.write(mol)
        written += 1
    writer.close()
    return written


def write_receptor_pdbqt(pdb: Path, out: Path, timeout: int = 600) -> bool:
    """Convert a receptor PDB to AutoDock PDBQT with Open Babel."""
    if out.is_file() and out.stat().st_size > 0:
        return True
    if not OBABEL.is_file():
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([str(OBABEL), '-ipdb', str(pdb), '-opdbqt',
                             '-O', str(out), '-xr'],
                            capture_output=True, text=True, timeout=timeout)
    return result.returncode == 0 and out.is_file() and out.stat().st_size > 0


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #
def pose_sdf_complete(path: Path, expected: int) -> bool:
    """Whether ``path`` holds exactly ``expected`` readable poses.

    File existence is not enough: an interrupted write leaves a short but
    non-empty SDF, and a 0-byte file also exists.  Both must be rebuilt, so the
    check is a record count.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    readable = sum(1 for mol in supplier if mol is not None)
    return readable == expected


def build(out_dir: Path | None = None, targets: list[str] | None = None,
          with_pdbqt: bool = True) -> dict:
    """Build (or top up) the CASF L2 input bundle.

    Each target gets its own directory holding the pose SDF, the reference
    ligand and the receptor; ``inputs.json`` indexes them so the scorers never
    need to know how CASF is laid out.
    """
    out_dir = Path(out_dir or base_paths.cache_family('casf_l2', 'inputs')
                   or base_paths.COHORT_ROOT['casf_l2'] / 'inputs')
    out_dir.mkdir(parents=True, exist_ok=True)

    order = pose_order()
    index = out_dir / 'inputs.json'
    # Building a subset must not shrink the bundle: a top-up run for a few
    # targets has to merge with whatever is already indexed.
    existing: dict[str, dict] = {}
    if targets and index.is_file():
        try:
            existing = {c['case_id']: c
                        for c in json.loads(index.read_text()).get('cases', [])}
        except (OSError, ValueError):
            existing = {}
    targets = targets or sorted(order)
    built, skipped = [], []
    for target in targets:
        folder = out_dir / target
        folder.mkdir(exist_ok=True)
        protein = CORESET / target / f'{target}_protein.pdb'
        ref = CORESET / target / f'{target}_ligand.sdf'
        if not protein.is_file() or not ref.is_file():
            skipped.append((target, 'coreset input missing'))
            continue
        sdf = folder / 'poses.sdf'
        try:
            if not pose_sdf_complete(sdf, len(order[target])):
                write_pose_sdf(target, order[target], sdf)
                if not pose_sdf_complete(sdf, len(order[target])):
                    raise ValueError(f'{target}: pose SDF incomplete after write')
        except (KeyError, ValueError, OSError) as exc:
            skipped.append((target, f'{type(exc).__name__}: {exc}'))
            continue

        entry = dict(case_id=target, cohort='casf_l2', pose_ids=order[target],
                     protein=str(protein), reference_ligand=str(ref),
                     ligands=str(sdf), input_ok=True)
        if with_pdbqt:
            pdbqt = folder / 'receptor.pdbqt'
            if write_receptor_pdbqt(protein, pdbqt):
                entry['receptor_pdbqt'] = str(pdbqt)
            else:
                entry['receptor_pdbqt'] = None
        built.append(entry)
        if len(built) % 25 == 0:
            print(f'casf inputs {len(built)}/{len(targets)} '
                  f'skipped={len(skipped)}', flush=True)

    doc = dict(cohort='casf_l2', cases=built, skipped=skipped,
               note='candidate set copied from the frozen casf_metadata.json '
                    'pose order; official decoys only, no crystal conformation')
    if existing:
        merged = dict(existing)
        merged.update({c['case_id']: c for c in built})
        doc['cases'] = [merged[t] for t in sorted(merged)]
        doc['note'] += f'; merged with {len(existing)} previously indexed targets'
    index.write_text(json.dumps(doc, indent=1))
    print(f'casf inputs: built={len(built)} skipped={len(skipped)} '
          f'indexed={len(doc["cases"])}')
    for target, why in skipped[:5]:
        print(f'  SKIP {target}: {why}')
    return doc


def load(cohort: str = 'casf_l2') -> dict:
    """Read the bundle index (build it first with :func:`build`)."""
    path = base_paths.COHORT_ROOT[cohort] / 'inputs' / 'inputs.json'
    if not path.is_file():
        raise FileNotFoundError(f'no CASF input bundle at {path}; run '
                                f'`python -m pose_ranker.baselines casf-inputs`')
    return json.loads(path.read_text())
