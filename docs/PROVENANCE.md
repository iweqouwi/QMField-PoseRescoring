# Provenance

## Source tree

The release was extracted on 2026-12-06 from the internal project root
`<project root>/downstream_pose` on the build server.  The build server layout is
not reproduced here because it is not part of the scientific record. The internal tree is not a git repository, so no commit identifier
exists; provenance is established by SHA-256 instead.

## File-level binding

| Group | Bound by |
|---|---|
| every shipped file | `MANIFEST.sha256` at the repository root |
| immutable evidence archive | `evidence/FINAL_20261028/MANIFEST.sha256` |
| E2 predictions | `data/e2/eval_e2/prediction_lock.json` (SHA-256 of `predictions.json`) |
| E2 compact predictions | `data/e2/eval_e2_slim/prediction_lock.json` |
| CASF predictions | `data/e2/eval_casf/prediction_lock.json` |
| CASF compact predictions | `data/e2/eval_casf_slim/prediction_lock.json` |
| E2 membership | `data/e2/e2_cohort_lock.json` |
| E2 candidates | `data/e2/e2_candidates_lock.json` |
| boosters | `prediction_lock.json.model_sha256` (per arm, per seed) |

`MANIFEST.sha256` can be regenerated from the files actually present with:

```bash
python scripts/build_manifest.py
```

The evidence archive has its own `build_manifest.py`; do **not** regenerate it after
copying files into `evidence/`, because its manifest is the original archive's integrity
record.

## Mapping from the internal tree

| Release path | Internal path |
|---|---|
| `src/pose_ranker/` | `src/pose_ranker/` |
| `src/pipeline_state/` | `src/pipeline_state/` (path constants only) |
| `models/` | `models/` |
| `data/e2/` | `manuscript/current_round_analysis/module_I/expansion_20261027/` (selected files) |
| `data/e2/eligibility.csv` | `manuscript/current_round_analysis/module_I/unified_model_20261026/external_revised_rmsd_gated_v1/eligibility.csv` |
| `data/casf/` | `<pipeline state root>/casf/` |
| `data/quantum_evidence/` | `<pipeline state root>/quantum_evidence/` (selected files) |
| `data/baselines/` | `<pipeline state root>/baselines/` (score caches only) |
| `evidence/FINAL_20261028/` | `manuscript/current_round_analysis/module_I/FINAL_20261028/` |

## Exclusions

The following were deliberately excluded because they are either regenerable, third-party
or already published elsewhere:

* development tensors and the prepared QM/MM pool (Zenodo `10.5281/zenodo.22144811`);
* baseline re-run inputs (`deeprmsd_inputs/`, CASF `inputs/`), regenerable with
  `pose_ranker.baselines`;
* third-party code and weights (GNINA, IGModel, DeepRMSD, CASF-2016);
* the CrossDocked2020 v1.3 type archive used only by the GNINA overlap audit;
* intermediate experiment directories, Python bytecode, logs and editor backups.
