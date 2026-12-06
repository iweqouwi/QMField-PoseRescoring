# Release notes — v1.0.0-r2 (2026-12-06)

This repository is a curated extract of the internal `downstream_pose` tree used to
produce the Bioinformatics R2 submission. It contains the pose-scoring half only; the
density-prediction half is released separately as `PLSurfaceStage1`.

## What was kept unchanged

* Every numerical module that produces a reported number: `features`, `stats`,
  `evaluate`, `casf`, `cohort`, `splits`, `train`, `score`, and the complete
  `baselines` package.
* All constants that define the frozen protocol: hyper-parameters, seeds, feature
  layouts, cohort gates, bootstrap seed and resample count.
* The public API (`pose_ranker.score.rank_case`, `python -m pose_ranker ...`).
* The delivered boosters, byte-for-byte.
* The frozen evidence archive including its own manifest.

## What was changed for the release

| Change | Reason |
|---|---|
| `pose_ranker.paths` defaults rebased to the repository layout (`data/e2`, `data/casf`, `data/baselines`, `evidence/...`) | the internal tree pointed at the build-server state root and `manuscript/...` |
| `pipeline_state.STATE_ROOT` defaults to `<repo>/state` | same; the production state is not part of this release |
| Removed `pose_ranker/tensors.py` and `pose_ranker/isolation.py` | both call the production pipeline (`poseops`, `fw_common`), which is not shipped; their outputs (tensors and the four-layer certificate) are shipped instead |
| Removed the `isolate` and `tensors` CLI subcommands | corresponding modules removed |
| Removed `src/benchmarks/` | production raw-input adapters, not used by any pose-ranking code path |
| `selftest` defaults to the shipped E2 tensors (`--cohort e2`) | the development pool is not shipped; the E2 tensors exercise the same code |
| Hard-coded third-party locations (`GNINA`, `IGModel`, `DeepRMSD`, CASF-2016, Open Babel, MMseqs2) now resolve from environment variables with neutral defaults | reproducibility on a machine other than the build server |
| Added `scripts/`, `docs/`, `MANIFEST.sha256`, `requirements*.txt` | review usability and integrity |

No numerical constant, feature definition, model file or data label was modified.

## What is not shipped

| Item | Reason | Where to get it |
|---|---|---|
| development tensors (342 MB, one 277 MB file) | exceeds GitHub's 100 MB per-file limit | QMField data archive, `10.5281/zenodo.22144811` |
| prepared QM/MM pool and feature receipts | 65 GB, already published as QMField | Zenodo record |
| density/feature-generation pipeline | separate paper component | `PLSurfaceStage1` |
| GNINA binary, IGModel checkout + checkpoint, DeepRMSD checkout | third-party licences | upstream projects |
| CASF-2016 official decoys/coreset | third-party data | CASF-2016 distribution |
| CrossDocked2020 v1.3 type archive (3.7 GB) | only needed to recompute the GNINA overlap audit | original source |

## Verification performed before publication

| Check | Result |
|---|---|
| `pose_ranker selftest --cohort e2 --cases 5` | `case_matrix == slim_matrix` for `VQ_L3`, `VQ_L3_zero`, `VG_L3` |
| `pose_ranker evaluate-e2` | 280/405, `metrics.json` byte-identical to the archive |
| `pose_ranker evaluate-e2 --family slim` | 284/405, byte-identical |
| `pose_ranker evaluate-casf` | 255/285, byte-identical |
| compact-arm CASF recomputation | 248/285, byte-identical |
| `pose_ranker cohort` | 405 primary / 314 unseen, identical lock |
| `pose_ranker.baselines inventory` | expected cache counts for all families |
| `scripts/inference_example.py` | single-case score and ordering bit-identical to the archived prediction |
| `sha256sum -c MANIFEST.sha256` | all files match |

## Known differences from the internal tree

* Internal Chinese working documents (pipeline operations, decisions, performance logs)
  are not reproduced; the final Chinese result report is preserved inside
  `evidence/FINAL_20261028/`.
* `requirements.txt` pins released package versions rather than the internal wheel
  directory. LightGBM 4.7.x is required for bit-identical booster inference; any 4.x
  release loads the text models, but histogram summation order can change the last bits.
* The `VG2QI` / `VQ_L3` naming has no version suffix, by design. See `docs/PROTOCOL.md`.
