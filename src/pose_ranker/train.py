"""Train the delivered rankers and their ablation arms.

There is **one** evaluation set in this project — the E2 four-layer isolated
cohort (:mod:`pose_ranker.cohort`, 405 cases).  Training therefore produces
boosters and development-side sanity numbers only; it never scores a held-out
round.  Scoring E2 is a separate step (:mod:`pose_ranker.evaluate`) so that the
prediction lock is written before any label is read.

Protocol (frozen before any E2 label is read)
---------------------------------------------
split
    :func:`pose_ranker.splits.development_split` — train 6,795 / val 1,067;
    585 retired-holdout and 240 contamination cases excluded from the fit.
learner
    one LightGBM ``lambdarank`` set for every arm (``features.HYPER``), 1,000
    rounds, truncation 3, ``init_score = -z(Vina)``.  **No per-arm search.**
validation pass
    one seed (42) on ``val``, reported only.  It never selects an arm.
refit
    ``train + val`` (7,862 cases), seeds 42/43/44; the three residual
    predictions are averaged.
E2
    never touched here.  The cohort is scored later from the saved boosters.

Why a delta anchor
------------------
``init_score = -z(Vina)`` makes every booster learn a *residual* on top of the
docked score.  Two arms therefore differ only by the information in their extra
blocks, not by how much of the Vina signal they had to relearn.

Outputs (per arm)
-----------------
``model_<arm>_seed<s>.txt``   booster
``scores_<arm>.npz``          residual predictions on every development case
                              (for the gain/diagnostic analyses)
``train_report.json``         development metrics, hyper-parameters, booster hashes
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import features, paths, splits, stats


def train(arms: list[str] | None = None, family: str = 'full',
          out_dir: Path | None = None, threads: int = 96,
          rounds: int | None = None) -> dict:
    """Train one family of arms and write boosters + scores.

    ``family='full'`` -> the eleven ``VG2QI``-family arms (``features.ARMS``)
    ``family='slim'`` -> the eight slim-geometry arms (``features.SLIM_ARMS``)
    """
    paths.add_lightgbm_path()
    import lightgbm as lgb  # noqa: F401  (import check before the long loop)

    out_dir = Path(out_dir or paths.OUT)
    arms = arms or (features.ARMS if family == 'full' else features.SLIM_ARMS)
    build = features.matrix if family == 'full' else features.slim_matrix
    dims = features.dims if family == 'full' else features.slim_dims
    rounds = rounds or features.ROUNDS
    features.HYPER['num_threads'] = threads

    roles, clusters, info = splits.development_split()
    blk = features.Blocks()
    print(json.dumps(info), flush=True)

    rows = splits.case_rows(blk, roles)
    train_rows, val_rows, refit_rows = splits.fit_rows(blk, roles)
    print({role: len(values) for role, values in rows.items()},
          'refit', len(refit_rows), flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'split': info, 'hyper': dict(features.HYPER), 'rounds': rounds,
              'seeds': list(features.SEEDS), 'family': family, 'arms': {}}

    for arm in arms:
        started = time.time()
        x_train = build(blk, arm, train_rows)
        x_val = build(blk, arm, val_rows)

        dataset = lgb.Dataset(x_train.reshape(-1, x_train.shape[-1]),
                              label=(blk.y[train_rows] <= 2).astype(int).ravel(),
                              group=[features.POSES_PER_CASE] * len(train_rows),
                              init_score=-blk.f['b'][train_rows].ravel())
        model = lgb.train(features.lgb_params(42), dataset, num_boost_round=rounds)
        predicted = model.predict(x_val.reshape(-1, x_val.shape[-1])
                                  ).reshape(len(val_rows), features.POSES_PER_CASE) \
            - blk.f['b'][val_rows]
        val_hit = stats.hit_vector(predicted, blk.y[val_rows])
        val_macro = stats.macro_by_group(
            val_hit, [clusters[c] for c in blk.ids if roles.get(c) == 'val'])
        del dataset, model, x_val
        print(f'{arm} val top1={int(val_hit.sum())}/{len(val_rows)} '
              f'macro={val_macro:.2f} ({time.time() - started:.0f}s)', flush=True)

        x_refit = build(blk, arm, refit_rows)
        dataset = lgb.Dataset(x_refit.reshape(-1, x_refit.shape[-1]),
                              label=(blk.y[refit_rows] <= 2).astype(int).ravel(),
                              group=[features.POSES_PER_CASE] * len(refit_rows),
                              init_score=-blk.f['b'][refit_rows].ravel())
        dev_predictions = []
        for seed in features.SEEDS:
            model = lgb.train(features.lgb_params(seed), dataset, num_boost_round=rounds)
            model.save_model(str(out_dir / f'model_{arm}_seed{seed}.txt'))
            dev_predictions.append(
                model.predict(x_refit.reshape(-1, x_refit.shape[-1])
                              ).reshape(len(refit_rows), features.POSES_PER_CASE)
                - blk.f['b'][refit_rows])
            del model
        dev_score = np.mean(dev_predictions, axis=0)

        np.savez_compressed(out_dir / f'scores_{arm}.npz',
                            dev=dev_score.astype('f4'),
                            refit_rows=refit_rows.astype('i4'))
        dev_hit = stats.hit_vector(dev_score, blk.y[refit_rows])
        entry = dict(dim=dims(arm), val_top1=int(val_hit.sum()), val_n=len(val_rows),
                     val_macro=round(val_macro, 4),
                     refit_top1=int(dev_hit.sum()), refit_n=len(refit_rows),
                     refit_pct=round(100 * float(dev_hit.mean()), 2),
                     seconds=round(time.time() - started, 1),
                     model_sha256={str(out_dir / f'model_{arm}_seed{s}.txt'):
                                   features.sha(out_dir / f'model_{arm}_seed{s}.txt')
                                   for s in features.SEEDS})
        if family == 'slim':
            entry['quantum_share'] = round(features.slim_quantum_share(arm), 2)
            entry['blocks'] = features.layout(arm)
        report['arms'][arm] = entry
        print(json.dumps({arm: {k: v for k, v in entry.items()
                                if k != 'model_sha256'}}), flush=True)
        (out_dir / 'train_report.json').write_text(json.dumps(report, indent=1))
        del x_train, x_refit, dataset

    print(json.dumps(report['arms'], indent=1))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('full', 'slim'), default='full')
    parser.add_argument('--arms', nargs='*', default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--threads', type=int, default=96)
    parser.add_argument('--rounds', type=int, default=None)
    args = parser.parse_args(argv)
    train(args.arms, args.family, args.output, args.threads, args.rounds)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
