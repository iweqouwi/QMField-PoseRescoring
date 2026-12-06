# QMField-PoseRescoring

Code, trained weights and frozen evidence for the **pose-rescoring** component of

> **Rapid QM/MM electron density prediction for protein–ligand interfaces and pose
> rescoring**
> Kun Hou, Qian Xie, Changzhi Jiang, Gang Logan Liu, Juan Liu, Chengbin Hou,
> Junrong Huang, Bingli Jiao, Tianying Zhang, Xiangrong Liu
> *Bioinformatics* (Original Paper, Structural Bioinformatics), submission R2, 2026.

The companion repository for the density-prediction half of the paper is
[`PLSurfaceStage1_review_release_v1`](https://github.com/iweqouwi/PLSurfaceStage1_review_release_v1); the QMField v1 data
are archived at [doi:10.5281/zenodo.22144811](https://doi.org/10.5281/zenodo.22144811).

This repository contains **only the pose-ranking half**: the four-layer isolated
generalisation cohort (E2, 405 complexes), the CASF-2016 docking-power L2 benchmark
(285 targets), the two delivered LightGBM rankers, the eleven public baselines they are
compared with, and every locked prediction and metric behind the reported tables.

---

## 1. What is in the release

| Item | Contents |
|---|---|
| `src/pose_ranker/` | Feature blocks, frozen learner, E2/CASF evaluators, baseline layer, single-case inference |
| `models/` | Delivered boosters — `VG2QI` (3,899 columns) and `VQ_L3` (251 columns), three seeds each |
| `data/e2/` | E2 tensors (579 prepared cases), candidate list, isolation certificate, cohort lock, locked predictions and metrics |
| `data/casf/` | CASF-2016 L2 label-free projection lock, official RMSD pools, 285-target folds, locked predictions and metrics |
| `data/baselines/` | Per-pose scores of every public baseline re-scored on the identical candidate pools |
| `data/quantum_evidence/` | CASF feature archive and case metadata used by the CASF scorer |
| `evidence/FINAL_20261028/` | Immutable evidence archive with its own `MANIFEST.sha256` |
| `scripts/` | One-command reproduction, integrity verification and a worked inference example |
| `docs/` | Protocol, data dictionary, reproducibility guide, model card, release notes |

Not shipped (see [§7](#7-scope-and-data-availability)): the development tensors, the
prepared QM/MM pool, and the feature-generation pipeline. They belong to the
density-prediction release and the Zenodo dataset.

---

## 2. Reported results

Top-1 near-native recovery: the highest-ranked candidate has a heavy-atom RMSD
≤ 2.0 Å from the crystal pose.

### E2 — four-layer isolated generalisation cohort (405 complexes, 358 receptor clusters)

| Method | Top-1 | % | Coverage |
|---|---:|---:|---:|
| GNINA 1.3 CNNscore | 307 | 75.80 | 405/405 |
| **`VQ_L3` (delivered)** | **284** | **70.12** | 405/405 |
| **`VG2QI` (delivered)** | **280** | **69.14** | 405/405 |
| IGModel RMSD | 237 | 58.66 | 404/405 |
| Vina | 221 | 54.57 | 405/405 |
| DeepRMSD + Vina (50/50) | 202 | 49.88 | 405/405 |
| RTMScore ensemble (3) | 198 | 49.50 | 400/405 |
| GenScore ensemble (3) | 197 | 49.25 | 400/405 |
| PIGNet2 ensemble (4) | 180 | 49.45¹ | 364/405 |

¹ Unscored cases count as misses (`pct_full`), so partial coverage can never help a
method's rank. Full table and paired cluster-bootstrap tests: `data/e2/eval_e2/metrics.json`.

### CASF-2016 docking-power L2 (285 targets, 58 protein groups)

| Method | Top-1 | % | Source |
|---|---:|---:|---|
| GenScore ensemble (3) | 260/285 | 91.23 | frozen evidence |
| GNINA 1.3 CNNscore | 258/285 | 90.53 | re-run |
| RTMScore ensemble (3) | 256/285 | 89.82 | frozen evidence |
| **`VG2QI` (delivered)** | **255/285** | **89.47** | this work |
| **`VQ_L3` (delivered)** | **248/285** | **87.02** | this work |
| Vina | 243/285 | 85.26 | this work |

`VG2QI` is statistically indistinguishable from GNINA and the GenScore ensemble on
CASF, and is significantly better than Vina (+4.21 pp, p = 0.020). On E2, GNINA remains
the strongest method (75.80 %); the paper reports this openly.

### Quantum-feature increments (E2, paired over receptor clusters)

| Comparison | Δ Top-1 | 95 % CI | p |
|---|---:|---|---:|
| Vina context + quantum vs Vina context (`VQ − V`) | **+7.41 pp** | [+3.50, +11.42] | 0.00035 |
| Full geometry + quantum vs matched geometry (`VG2Q − VG2`) | **+3.70 pp** | [+0.97, +6.53] | 0.017 |
| Compact geometry + quantum vs matched geometry (`VQ_L3 − VG_L3`) | **+4.69 pp** | [+1.42, +8.00] | 0.010 |
| Full geometry, quantum block permuted (`VG2Q − VG2Q_shuffle`) | −2.96 pp | [−5.69, −0.25] | 0.050 |
| Compact geometry, quantum block permuted (`VQ_L3 − VQ_L3_shuffle`) | −6.91 pp | [−10.19, −3.69] | <0.0001 |

The archive reports all eleven `VG2QI`-family arms and all eight compact-geometry arms;
see `data/e2/eval_e2/metrics.json` and `data/e2/eval_e2_slim/metrics.json`.

---

## 3. Quick start

```bash
git clone https://github.com/iweqouwi/QMField-PoseRescoring.git
cd QMField-PoseRescoring

python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

export PYTHONPATH="$PWD/src"
python -m pose_ranker --help
```

The two reported evaluations need **NumPy only**. LightGBM is needed only for
single-case scoring and for retraining; RDKit is needed only for retraining.

---

## 4. Reproduce the reported tables

```bash
bash scripts/reproduce_all.sh
```

The script re-runs the four archived evaluations *in place*, compares every regenerated
`metrics.json` byte-for-byte with the shipped copy, and fails loudly on any difference.
Expected result (verified on the archive, 2026-10-30):

```
E2 405, full family        : 280/405  (69.14 %)
E2 405, compact family     : 284/405  (70.12 %)
CASF L2 285, full family   : 255/285  (89.47 %)
CASF L2 285, compact family: 248/285  (87.02 %)
all four metrics files byte-identical to the archive
```

Individual commands:

```bash
python -m pose_ranker evaluate-e2                 # E2, VG2QI + 11 baselines
python -m pose_ranker evaluate-e2 --family slim   # E2, VQ_L3 + 11 baselines
python -m pose_ranker evaluate-casf               # CASF L2, VG2QI + baselines
python -m pose_ranker baselines availability      # cache/rerun status per baseline
```

`evaluate-casf --family slim` is not a CLI option; the compact-arm CASF table is
recomputed by `scripts/reproduce_casf_slim.py`, which calls
`pose_ranker.casf.evaluate(out_dir=data/e2/eval_casf_slim)`.

---

## 5. Single-case inference

```bash
python scripts/inference_example.py --case v3_mine_9ryl_9ryl_lig
```

```python
from pose_ranker import score

ranking = score.rank_case('VG2QI', v=v, q=q, g=g, res=res, b=b)  # (P,)
best = int(ranking.argmax())
```

Inputs are the per-pose blocks of one case: `v` (P, 5), `q` (P, 27), `g` (P, 338),
`res` (P, 1,470), `b` (P). A case may carry fewer than 20 candidates; the blocks are
built per case and never padded. If any pose lacks a valid quantum block, the whole case
falls back to plain Vina — the same rule used by the CASF evaluation. A partial quantum
block is never mixed with a full one.

Each model averages the residual predictions of three seed-42/43/44 boosters on top of
`init_score = -z(Vina)`, with the thread count pinned to 32 so a single-case score is
bit-comparable with the archived batch predictions.

---

## 6. Repository layout

```
QMField-PoseRescoring/
├── src/
│   ├── pose_ranker/
│   │   ├── paths.py          every data/model location, env-overridable
│   │   ├── features.py       V/Q/Ge/Gr blocks, frozen learner, tensor builders
│   │   ├── descriptors.py    10 published raw descriptors -> 7 model columns
│   │   ├── splits.py         frozen development split (train/val + retired holdout)
│   │   ├── cohort.py         E2 G1/G2 gate -> 405-case lock
│   │   ├── train.py          11 full-family arms / 8 compact-family arms
│   │   ├── evaluate.py       score + lock E2, recompute metrics and contrasts
│   │   ├── casf.py           CASF L2 scoring (feature-limited) and recomputation
│   │   ├── score.py          single-case inference
│   │   ├── stats.py          cluster bootstrap, macro accuracy, paired counts
│   │   └── baselines/        registry, cache loader, contrasts, re-run adapters
│   └── pipeline_state/       path constants only (production state is not shipped)
├── models/{VG2QI,VQ_L3}/     model_<arm>_seed{42,43,44}.txt
├── data/{e2,casf,baselines,quantum_evidence}/
├── evidence/FINAL_20261028/  immutable archive + MANIFEST.sha256
├── docs/
└── scripts/
```

---

## 7. Scope and data availability

| Item | Status |
|---|---|
| E2 tensors, candidate list, isolation and cohort locks | **shipped** (`data/e2`) |
| CASF L2 projection lock, RMSD pools, folds | **shipped** (`data/casf`) |
| Baseline per-pose scores | **shipped** (`data/baselines`) |
| Delivered weights (6 boosters) | **shipped** (`models`) |
| Development tensors (6,795 train / 1,067 val) | **not shipped** (342 MB; 277 MB single file exceeds GitHub's 100 MB limit) |
| Prepared QM/MM pool and feature receipts | **not shipped** — Zenodo `10.5281/zenodo.22144811` |
| Density/feature-generation pipeline | separate release: `PLSurfaceStage1` |
| Third-party baseline code (GNINA, IGModel, DeepRMSD) | **not shipped** — upstream repositories and official checkpoints |

Consequences: `score-e2`, `evaluate-e2`, `evaluate-casf`, `cohort`, `selftest` and
single-case inference run on shipped data. `train` and `split` run only after the
development tensors are restored from the dataset archive; `baselines gnina|igmodel|
deeprmsd` need the third-party checkouts (see `docs/REPRODUCIBILITY.md`).

---

## 8. Integrity

Three independent locks bind the reported numbers:

1. **Cohort lock** — `data/e2/e2_cohort_lock.json` fixes the 405 members and the 314
   never-seen subset before any score exists (`models_used_for_membership=false`,
   `scores_read=false`).
2. **Prediction locks** — `prediction_lock.json` in each `eval_*` directory records the
   SHA-256 of `predictions.json` and `labels_read=false`. Evaluation re-hashes the
   predictions and refuses to run if they were edited.
3. **Evidence manifest** — `evidence/FINAL_20261028/MANIFEST.sha256` binds the archived
   evidence files; `MANIFEST.sha256` at the repository root binds every shipped file.

```bash
bash scripts/verify_release.sh
```

---

## 9. Environment variables

All defaults are repository-relative; override only when relocating data.

| Variable | Default |
|---|---|
| `POSE_RANKER_ROOT` | repository root |
| `POSE_RANKER_E2` | `data/e2` |
| `POSE_RANKER_CASF` | `data/casf` |
| `POSE_RANKER_QUANTUM_EVIDENCE` | `data/quantum_evidence` |
| `POSE_RANKER_BASELINES` | `data/baselines` |
| `POSE_RANKER_EVIDENCE` | `evidence/FINAL_20261028/evidence` |
| `POSE_RANKER_MODELS` | `models` |
| `POSE_RANKER_DEV` | `data/development` (not shipped) |
| `POSE_RANKER_POOL` | `data/prepared` (not shipped) |
| `POSE_RANKER_LIGHTGBM` | `vendor/lightgbm` (optional wheel pin) |
| `POSEOPS_STATE_ROOT` | `state/` (production pipeline only) |

---

## 10. Citation and contact

If you use this code or the QMField data, please cite the paper above and the dataset:

```bibtex
@article{hou2026qmfield,
  title   = {Rapid {QM/MM} electron density prediction for protein--ligand
             interfaces and pose rescoring},
  author  = {Hou, Kun and Xie, Qian and Jiang, Changzhi and Liu, Gang Logan and
             Liu, Juan and Hou, Chengbin and Huang, Junrong and Jiao, Bingli and
             Zhang, Tianying and Liu, Xiangrong},
  journal = {Bioinformatics},
  year    = {2026},
  note    = {Original Paper, Structural Bioinformatics}
}
```

Correspondence: 20240861@fyust.edu.cn, zhangtianying@xmu.edu.cn, xrliu@xmu.edu.cn.

---

## 11. License

Code in this repository is released under the MIT License (see `LICENSE`). The QMField
data are distributed under the terms of the Zenodo record. Third-party baselines remain
under their own licenses and are **not** redistributed here.
