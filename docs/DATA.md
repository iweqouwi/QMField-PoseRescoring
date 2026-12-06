# Data dictionary

All arrays are NumPy `.npz` unless stated otherwise. All paths are relative to the
repository root. Nothing here is generated at run time except the four `metrics.json`
files written by the evaluation commands.

---

## 1. `data/e2/` — E2 generalisation cohort

### 1.1 Tensors

| File | Keys / shape | Meaning |
|---|---|---|
| `e2_features.npz` | `v` (579, 20, 5), `q` (579, 20, 27), `g` (579, 20, 338), `b` (579, 20) | per-candidate Vina context, quantum block, geometry block, raw Vina energy |
| `e2_residue_g.npz` | `g` (579, 20, 1,470) | residue × receptor-element contact moments, layout `21 × 5 × 7 × 2` |
| `e2_labels.npz` | `rmsd` (579, 20) | heavy-atom RMSD to the crystal pose, Å |
| `e2_ids.json` | 579 strings | row order of every array above |
| `e2_candidates.csv` | one row per candidate case | `case_id`, receptor cluster, ligand/scaffold identifiers |
| `e2_candidates_lock.json` | JSON | SHA-256 of `e2_candidates.csv` and its row count |
| `_vqgb/<case_id>.npz` | `v` (20, 5), `q` (20, 27), `g` (20, 338), `b` (20), `pose_ids` (20) | per-case input, including the frozen candidate order |
| `_residue/<case_id>.npz` | `g` (20, 1,470) | per-case residue block used by the cohort gate |

Units and conventions:

* `b` is the raw AutoDock Vina energy in kcal mol⁻¹ (lower is better). The model's
  `init_score` is `-z(b)` computed **per case**.
* `v` columns are, in order: z-score of Vina, raw/10, min-shifted, rank, spread.
* `q` columns are the 27 raw quantum descriptors defined in the paper (Supplement S5):
  7 legacy columns followed by 10 raw descriptors × 2 contexts. The published 7 model
  columns are `E_ESP, V_X_A, V_X_W, V_X_R, Q_A, Q_W, Q_R`.
* `g` layout: `[log1p(contact histogram, 150) | log1p(scalars, 17) | local-z (167) |
  candidate consensus (4)]`. Indices 317–333 are the 17 geometry scalars used by the
  `VG2QI` product term.
* `res` layout: 21 residue classes × 5 receptor atom classes × 7 ligand elements ×
  2 potentials (Coulomb, exchange-repulsion), flattened to 1,470.

All 579 prepared cases have 20 candidates. Only 405 pass the E2 gates; the tensors keep
all 579 so the cohort can be re-frozen without rebuilding features.

### 1.2 Membership and isolation

| File | Content |
|---|---|
| `e2_isolation.json` | four-layer certificate: per-layer pass lists, `clean_case_ids` (605) |
| `e2_isolation.csv` | the same decision per candidate case, one row each |
| `e2_cohort.csv` | per-case G1/G2 facts: finite quantum, degenerate poses, best RMSD, previous exposure |
| `e2_cohort_lock.json` | frozen membership: `members_primary` (405), `members_primary_unseen` (314), `members_strict` (405), gate rules, counts |
| `eligibility.csv` | which cases were exposed in an earlier external analysis (`include=1`) |

`e2_cohort_lock.json` is the **membership authority**. Evaluation reads it and never
derives membership from a score.

### 1.3 Locked predictions and metrics

| Directory | Arm family | Files |
|---|---|---|
| `eval_e2/` | `VG2QI` + all 11 arms | `predictions.json`, `prediction_lock.json`, `metrics.json`, `baseline_contrasts.json`, `igmodel_contrasts.json` |
| `eval_e2_slim/` | `VQ_L3` + 8 compact arms | `predictions.json`, `prediction_lock.json`, `metrics.json`, `analysis.json` |
| `eval_casf/` | `VG2QI` | `predictions.json`, `prediction_lock.json`, `metrics.json`, `baselines.json` |
| `eval_casf_slim/` | `VQ_L3` and the VG2QI/VQ_L3 CASF comparison | `predictions.json`, `prediction_lock.json`, `metrics.json`, `fidelity_check.json` |

`predictions.json` (E2) has the shape:

```json
{"members": [405 case ids],
 "scores": {"<arm>": [[20 floats] × 405], ...},
 "protocol": {"denominator": 405, "candidates_per_case": 20,
              "init_score": "-z(Vina) per case", "seeds": [42, 43, 44],
              "rounds": 1000, "no_whole_case_fallback": true}}
```

Higher is better for every score. `Vina` appears as an arm with score `-b`.

`prediction_lock.json` records `predictions_sha256`, `labels_read: false`,
`cohort_sha256`, `n`, and the SHA-256 of every booster used. The evaluator refuses to
run if `predictions.json` no longer matches.

`metrics.json` stores `metrics`, `contrasts`, `baselines`, `baseline_contrasts`,
`unseen_subset`, `prediction_lock_sha256`, and `labels_read_after_lock: true`.

---

## 2. `data/casf/` — CASF-2016 docking-power L2

| Path | Content |
|---|---|
| `casf_projection/input_lock.json` | label-free projection lock: 285 targets, pose order, SHA-256 of every input |
| `casf_projection/inputs_label_blind.jsonl` | one label-blind record per target (candidate identities and order, no RMSD) |
| `casf_projection/prepared.pkl` | prepared receptor/ligand objects used by the projection |
| `casf_projection/coverage.csv` | per-target coverage of the projection |
| `pools/<code>.json` | official RMSD pool: `{"candidates": [{"pose_id": ..., "rmsd_angs": ...}, ...]}` |
| `folds_285.csv` | `case_id, cluster_id`; 58 protein groups |

The crystal structure is **not** a candidate. The 285 targets and their pose order come
from `casf_metadata.json`; the pool files supply the official RMSD labels.

---

## 3. `data/quantum_evidence/` — CASF feature archive

| File | Content |
|---|---|
| `casf_features.npz` | per-pose quantum/geometry blocks for the CASF targets (label-free) |
| `casf_metadata.json` | 285 L2 targets plus higher-level entries; `condition == "L2"` selects the benchmark |
| `casf_predictions_label_blind.npz` | locked label-free CASF projections |
| `predictions_label_blind.npz` | locked label-free E2-round projections |

Only `casf_metadata.json` is required to recompute the reported CASF table;
`casf_features.npz` is needed only for the label-free projection.

---

## 4. `data/baselines/` — per-pose scores

```
baselines/
├── e2_405/
│   ├── vina.csv                  case_id, pose_id, vina_score   (flat file)
│   ├── gnina/<case>.json         CNNscore records
│   ├── igmodel/<case>.json       RMSD and pKd heads
│   ├── deeprmsd/<case>.json      DeepRMSD + Vina 50/50
│   ├── genscore/<case>.json      single + 3-seed ensemble
│   ├── rtm/<case>.json           single + 3-seed ensemble
│   └── pignet/<case>.json        single + ensemble
├── casf_l2/
│   ├── gnina/, igmodel/, deeprmsd/
│   └── _igmodel_worker.py
└── gnina_leakage_audit/          four-layer overlap audit, scripts, ids, sensitivity
```

Three cache shapes occur because the adapters were written at different times
(`dict` of series, `records` list, flat `vina.csv`). `pose_ranker.baselines.load`
normalises all of them to one float per pose in the caller's pose order, already
oriented so higher is better. Direction (higher/lower) is data in
`pose_ranker.baselines.registry`, never hard-coded at a call site.

Re-run inputs (`deeprmsd_inputs/`, CASF `inputs/`) are intentionally excluded: they are
reconstructible from the frozen pools with `pose_ranker.baselines casf-inputs`.

---

## 5. `evidence/FINAL_20261028/` — immutable archive

The folder is the byte-frozen archive of the final model round. It contains its own
`MANIFEST.sha256` and `MANIFEST.json`, valid **inside that directory**:

```bash
cd evidence/FINAL_20261028 && sha256sum -c MANIFEST.sha256
```

| Path | Content |
|---|---|
| `FINAL_REPORT_ZH.md` | the single result document (Chinese) |
| `PAPER_ZH.md`, `PAPER_MODULE_ZH.md` | manuscript material |
| `evidence/e2_isolation.json` | four-layer certificate |
| `evidence/e2_cohort_lock.json` | 405/314 cohort lock |
| `evidence/eval_e2_*.json` | locked E2 predictions, lock, metrics, contrasts |
| `evidence/eval_casf_*.json` | locked CASF predictions, lock, metrics |
| `evidence/casf_baselines.json` | frozen baseline metrics used by the CASF table |
| `evidence/diversity.json`, `strata_final.json`, `stability.json`, `mechanism.json` | supporting analyses |
| `build_manifest.py` | rebuilds `MANIFEST.sha256` from the files actually present |

The copies under `data/e2/eval_*` and `evidence/.../evidence/` are the same JSON
documents; the former are what the evaluator reads and rewrites, the latter are the
immutable copies bound by the archive manifest. `scripts/verify_release.sh` checks both.
