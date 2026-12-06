# `pose_ranker` — delivered pose-ranking models

Rank the candidate poses of one receptor and return a score per pose (higher is
better). There is one model family and two delivered configurations; the names carry no
version suffix because there are no older versions to distinguish.

| Model | Columns | What it is |
|---|---:|---|
| `VG2QI` | 3,899 | full quantum block + quantum-conditioned geometry products |
| `VQ_L3` | 251 | same learner and split, geometry compressed deterministically; quantum share 43 % |

Both are **LightGBM LambdaRank gradient-boosted trees** (1,000 trees, 63 leaves),
with `init_score = -z(Vina)` per case. The paper's ablation is "the same ranker retrained
with different inputs", not different networks.

---

## Quick start

```bash
export PYTHONPATH="$PWD/src"

python -m pose_ranker selftest --cohort e2 --cases 5   # tensor builder self-check
python -m pose_ranker evaluate-e2                      # E2 405, VG2QI + baselines
python -m pose_ranker evaluate-e2 --family slim        # E2 405, VQ_L3 + baselines
python -m pose_ranker evaluate-casf                    # CASF L2 285, VG2QI
python -m pose_ranker cohort --output /tmp/cohort      # re-freeze the E2 gate
python -m pose_ranker baselines availability           # cache / rerun status
```

Inference:

```python
from pose_ranker import score

ranking = score.rank_case('VG2QI', v=v, q=q, g=g, res=res, b=b)   # (P,)
best = int(ranking.argmax())
```

`v` (P, 5), `q` (P, 27), `g` (P, 338), `res` (P, 1,470), `b` (P). A case may carry fewer
than 20 candidates; blocks are built per case and never padded. If any pose lacks a valid
quantum block, the whole case falls back to plain Vina (the CASF rule); a partial quantum
block is never mixed with a full one.

---

## Feature blocks

| Block | Dims | Content |
|---|---:|---|
| `V` | 5 | Vina context: z-score, raw/10, min-shifted, rank, spread |
| `Q` | 27 raw / 108 expanded | 7 legacy columns + 10 raw descriptors × 2 contexts |
| `Ge` | 338 / 676 | 150 contact histogram + 17 scalars + 167 local-z + 4 consensus |
| `Gr` | 1,470 / 2,940 | 21 residue × 5 receptor class × 7 ligand element × 2 potentials |

`VG2QI` expands `Q` into four transforms (raw, delta-to-best-Vina, per-case mean,
per-case range) and multiplies 10 raw quantum channels by 17 geometry scalars (clipped
products) — 170 extra columns. `VQ_L3` compresses geometry deterministically: sums over
ligand elements / receptor atom classes and pairwise-merged distance shells. No PCA, no
fitted basis, no labels.

---

## Modules

| Module | Role |
|---|---|
| `paths` | every data/model location, environment-overridable |
| `features` | feature blocks, frozen learner, batch and per-case tensor builders |
| `descriptors` | 10 published raw descriptors → 7 model columns |
| `splits` | frozen development split and contamination removal |
| `cohort` | E2 G1/G2 gate → 405-case membership lock |
| `train` | 11 full-family arms / 8 compact-family arms |
| `evaluate` | score + lock E2, recompute metrics, contrasts and unseen subset |
| `casf` | CASF L2 scoring (feature-limited) and metric recomputation |
| `score` | single-case inference |
| `stats` | cluster bootstrap, macro accuracy, paired counts |
| `baselines` | registry, cache loader, paired contrasts, re-run adapters |

`train` and `split` need the development tensors, which are not shipped (see the
repository README). The evaluation and inference paths run entirely on the shipped data.

---

## Data contract

| Directory | Content |
|---|---|
| `data/e2` | E2 tensors (579 cases × 20 poses), candidate list, isolation and cohort locks, per-case `_vqgb`/`_residue` |
| `data/casf` | CASF L2 label-free projection, official RMSD pools, 285-target folds |
| `data/baselines` | per-pose scores of every public baseline |
| `data/quantum_evidence` | CASF feature archive and case metadata |
| `evidence/FINAL_20261028` | immutable evidence archive with its own manifest |

See `docs/DATA.md` for shapes, units and sign conventions.

---

## Reproduction

```bash
bash scripts/reproduce_all.sh    # regenerates four metrics.json and byte-compares
bash scripts/verify_release.sh   # checks manifests, locks, cohort, tensors, baselines
```

Expected: `E2 full 280/405`, `E2 compact 284/405`, `CASF full 255/285`,
`CASF compact 248/285`, all metrics files byte-identical to the archive.
