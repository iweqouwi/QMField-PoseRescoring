# Delivered boosters

| Directory | Model | Columns | Quantum share | Files |
|---|---|---:|---:|---|
| `VG2QI/` | full feature set + quantum-conditioned geometry | 3,899 | 2.8 % | `model_VG2QI_seed{42,43,44}.txt` |
| `VQ_L3/` | quantum-first, deterministically compressed geometry | 251 | 43 % | `model_VQ_L3_seed{42,43,44}.txt` |

Both are LightGBM LambdaRank boosters (1,000 trees, 63 leaves) with
`init_score = -z(Vina)`. Scoring averages the residual predictions of the three seeds.

See [`docs/MODEL_CARD.md`](../docs/MODEL_CARD.md) for intended use, performance and
limitations, and [`src/pose_ranker/README.md`](../src/pose_ranker/README.md) for the
input contract.

```python
from pose_ranker import score

ranking = score.rank_case('VG2QI', v=v, q=q, g=g, res=res, b=b)   # (P,)
```
