# Reproducibility guide

Two levels are supported:

| Level | Needs | Reproduces |
|---|---|---|
| **A. Reported tables** | Python + NumPy | every number in Table 1, Table S15 and Table S20, from the locked predictions and labels |
| **B. Single-case scoring** | A + LightGBM | the pose ranking of one complex from its feature blocks |
| **C. Retraining** | B + RDKit + development tensors | the six delivered boosters |

Level A is what a reviewer needs and what `scripts/reproduce_all.sh` runs. It never
reads a feature archive and never invokes LightGBM.

---

## 1. Environment

```bash
python --version            # 3.10–3.12 tested
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

`requirements.txt` pins the versions that produced the archive (NumPy 2.x, LightGBM
4.7.x). RDKit is optional and listed separately in `requirements-optional.txt`.

The archive was produced on Python 3.12 with NumPy 2.5.5 and LightGBM 4.7.0. Exact
byte-identity of `metrics.json` does not depend on the BLAS build: the computation is
pure NumPy integer/float arithmetic over fixed arrays, and the bootstrap uses a fixed
RNG seed (`stats.SEED = 20261026`, 20,000 resamples).

---

## 2. Verify the shipped files

```bash
bash scripts/verify_release.sh
```

This checks:

* every file listed in the repository `MANIFEST.sha256` exists with the recorded hash;
* `evidence/FINAL_20261028/MANIFEST.sha256` verifies inside its own directory;
* each `prediction_lock.json` matches the SHA-256 of its `predictions.json`;
* the cohort lock contains 405 primary and 314 never-seen members;
* the E2 tensors have 579 × 20 rows and the expected block widths;
* the CASF label pool has 285 targets and 22,777 pose-level RMSD values;
* every baseline cache family has the expected file count.

Expected tail:

```
PASS  manifest (N files)
PASS  evidence manifest
PASS  locks (4)
PASS  cohort 405/314
PASS  tensors 579x20
PASS  casf 285 targets / 22777 labels
PASS  baselines
ALL CHECKS PASSED
```

---

## 3. Reproduce the reported tables

```bash
bash scripts/reproduce_all.sh
```

It runs, in order:

```bash
python -m pose_ranker evaluate-e2                     # E2 405, VG2QI
python -m pose_ranker evaluate-e2 --family slim       # E2 405, VQ_L3
python -m pose_ranker evaluate-casf                   # CASF L2, VG2QI
python scripts/reproduce_casf_slim.py                 # CASF L2, VQ_L3
```

Before each run the script copies the shipped `metrics.json` to a temporary directory;
after the run it compares the regenerated file byte-for-byte. Expected output:

```
E2 405 full        : metrics.json identical
E2 405 slim        : metrics.json identical
CASF L2 full       : metrics.json identical
CASF L2 slim       : metrics.json identical
```

Expected headline numbers:

| Run | Top-1 |
|---|---|
| E2 405, `VG2QI` | 280 / 405 = 69.14 % |
| E2 405, `VQ_L3` | 284 / 405 = 70.12 % |
| CASF L2 285, `VG2QI` | 255 / 285 = 89.47 % |
| CASF L2 285, `VQ_L3` | 248 / 285 = 87.02 % |

If a metrics file differs, the script stops and prints a unified diff. A difference means
one of the locks was edited or a baseline cache was modified — not that the model
changed.

### Re-freeze the cohort (optional)

`python -m pose_ranker cohort` recomputes the G1/G2 gate from the shipped tensors and
the eligibility table, and rewrites `e2_cohort.csv` / `e2_cohort_lock.json`. The result
must be identical to the shipped lock (405 primary / 314 unseen). The script
`scripts/reproduce_cohort.sh` backs up both files, runs the gate and compares.

### Baseline availability

```bash
python -m pose_ranker baselines availability
python -m pose_ranker baselines inventory
```

The first prints, per method, whether cached scores exist and whether a fresh re-score is
possible with the code shipped here. GNINA, IGModel and DeepRMSD are re-runnable **only**
with their third-party checkouts and binaries; GenScore, RTMScore and PIGNet are frozen
evidence.

---

## 4. Single-case inference

```bash
python scripts/inference_example.py --case v3_mine_9ryl_9ryl_lig
python scripts/inference_example.py --case v3_mine_9ryl_9ryl_lig --model VQ_L3
```

The script loads `data/e2/_vqgb/<case>.npz`, calls `score.rank_case`, prints the score
of the top pose and compares it with the archived prediction in
`data/e2/eval_e2/predictions.json`. Expected: the ordering of all 20 candidates is
identical to the archived one, and the printed scores agree to floating-point tolerance.

Example output:

```
case          v3_mine_9ryl_9ryl_lig   (20 candidates)
model         VG2QI
top-1 pose    ad443_model3            score = 5.692406
archived      ad443_model3            score = 5.692406
identical ordering: yes   max |Δscore| = 0.000e+00
heavy-atom RMSD of top-1: 0.12 A  (near-native: yes)
```

`--model VQ_L3` prints the same for the compact model, whose archived top-1 may differ
on a case-by-case basis.

---

## 5. Retraining (level C)

Not runnable from this repository alone: the development tensors
(`features_ext.npz` 73 MB, `residue_g_ext.npz` 277 MB, labels, ids, split CSVs) are part
of the QMField data archive and are not shipped because the residue file exceeds
GitHub's 100 MB per-file limit.

With the archive mounted at `data/development`:

```bash
export POSE_RANKER_DEV=/path/to/development
python -m pose_ranker split --output runs/split.csv
python -m pose_ranker selftest --cohort dev --cases 5
python -m pose_ranker train --family full  --threads 96
python -m pose_ranker train --family slim  --threads 96
```

Training writes `model_<arm>_seed<s>.txt`, `scores_<arm>.npz` and `train_report.json`
under `runs/model`. The delivered boosters were produced with exactly these commands;
`train.py` documents the one validation pass (seed 42) that is reported but never used
to select an arm.

---

## 6. Re-running public baselines (optional)

| Method | Requirement | Command |
|---|---|---|
| GNINA 1.3 | official `gnina` binary; `POSE_RANKER_GNINA` | `python -m pose_ranker.baselines gnina --cohort e2_405` |
| IGModel | checkout + dedicated dgl 2.2.1 env; `POSE_RANKER_IGMODEL`, `POSE_RANKER_IGMODEL_PYTHON` | `python -m pose_ranker.baselines igmodel --cohort e2_405` |
| DeepRMSD | upstream checkout with official checkpoint; `POSE_RANKER_DEEPRMSD` | `python -m pose_ranker.baselines deeprmsd --cohort e2_405` |
| CASF inputs | official CASF-2016 tree; `POSE_RANKER_CASF2016`, `POSE_RANKER_OBABEL` | `python -m pose_ranker.baselines casf-inputs --verify` |

These adapters are shipped for completeness; their third-party code and weights are not
redistributed. Re-scored values become the live rows; frozen-evidence rows are never
mixed into the paired contrasts.

---

## 7. Known limits

* **CASF re-scoring from raw features is impossible.** The 1,470-d residue archive was
  lost with a retired round. `casf.score` raises for arms whose blocks are missing
  instead of silently computing a different table. `evaluate-casf` (the reported path)
  does not need features and is fully reproducible.
* **Quantum descriptors are not recomputed.** Regenerating them requires the density
  pipeline and ~19,500 GPU pose tasks; the release starts from the published receipts.
* **Two `metrics.json` fields are order-dependent.** `json.dumps(..., indent=1)` keeps
  insertion order; Python 3.7+ preserves dict order deterministically, so the byte
  comparison is stable across runs.
* **The bootstrap p-values are nominal**, not adjusted for multiple comparisons, exactly
  as reported in the paper.
