"""Command line for the delivered pose-ranking models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cmd_split(args) -> int:
    from . import features, splits
    roles, clusters, info = splits.development_split()
    print(json.dumps(info, indent=1))
    blk = features.Blocks()
    rows = splits.case_rows(blk, roles)
    print(json.dumps({k: int(len(v)) for k, v in rows.items()}, indent=1))
    if args.output:
        splits.write_split(args.output, blk, roles, clusters)
        print(f'wrote {args.output}')
    return 0


def _cmd_cohort(args) -> int:
    from . import cohort
    cohort.freeze(args.output)
    return 0


def _cmd_train(args) -> int:
    from . import train
    train.train(args.arms, args.family, args.output, args.threads, args.rounds)
    return 0


def _cmd_score_e2(args) -> int:
    from . import evaluate
    evaluate.score(family=args.family, arms=args.arms,
                   model_dir=args.models, out_dir=args.output)
    return 0


def _cmd_evaluate_e2(args) -> int:
    from . import evaluate
    evaluate.evaluate(family=args.family)
    return 0


def _cmd_score_casf(args) -> int:
    from . import casf
    casf.score(arms=args.arms, model_dir=args.models, out_dir=args.output)
    return 0


def _cmd_evaluate_casf(args) -> int:
    from . import casf
    casf.evaluate(args.output)
    return 0


def _cmd_baselines(args) -> int:
    from .baselines.__main__ import main as baseline_main
    argv = [args.action]
    if args.action in ('availability', 'deeprmsd'):
        argv += ['--cohort', args.cohort]
    return baseline_main(argv)


def _cmd_selftest(args) -> int:
    from . import features
    features.selftest(args.cases, prefix=args.cohort)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='pose_ranker', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('split', help='print (and optionally write) the frozen development split')
    p.add_argument('--output', type=Path, default=None)
    p.set_defaults(func=_cmd_split)

    p = sub.add_parser('cohort', help='freeze the 405-case E2 cohort')
    p.add_argument('--output', type=Path, default=None)
    p.set_defaults(func=_cmd_cohort)

    p = sub.add_parser('train', help='train one arm family')
    p.add_argument('--family', choices=('full', 'slim'), default='full')
    p.add_argument('--arms', nargs='*', default=None)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--threads', type=int, default=96)
    p.add_argument('--rounds', type=int, default=None)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser('score-e2', help='score the E2 cohort and lock predictions')
    p.add_argument('--family', choices=('full', 'slim'), default='full')
    p.add_argument('--arms', nargs='*', default=None)
    p.add_argument('--models', type=Path, default=None)
    p.add_argument('--output', type=Path, default=None)
    p.set_defaults(func=_cmd_score_e2)

    p = sub.add_parser('evaluate-e2', help='recompute E2 metrics from the lock (incl. baselines)')
    p.add_argument('--family', choices=('full', 'slim'), default='full')
    p.set_defaults(func=_cmd_evaluate_e2)

    p = sub.add_parser('score-casf', help='score CASF L2 and lock the predictions')
    p.add_argument('--arms', nargs='*', default=None)
    p.add_argument('--models', type=Path, default=None)
    p.add_argument('--output', type=Path, default=None)
    p.set_defaults(func=_cmd_score_casf)

    p = sub.add_parser('evaluate-casf', help='recompute CASF L2 metrics from the lock')
    p.add_argument('--output', type=Path, default=None)
    p.set_defaults(func=_cmd_evaluate_casf)

    p = sub.add_parser('baselines', help='baseline caches, availability, DeepRMSD')
    p.add_argument('action', choices=('inventory', 'availability', 'deeprmsd'))
    p.add_argument('--cohort', default='e2_405')
    p.set_defaults(func=_cmd_baselines)

    p = sub.add_parser('selftest', help='check case_matrix == slim_matrix')
    p.add_argument('--cases', type=int, default=5)
    p.add_argument('--cohort', choices=('dev', 'e2'), default='e2',
                   help='tensor source; e2 ships with the release')
    p.set_defaults(func=_cmd_selftest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
