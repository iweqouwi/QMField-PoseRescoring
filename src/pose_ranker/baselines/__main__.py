"""Command line for the baseline comparison layer."""
from __future__ import annotations

import argparse
import json


def _cmd_inventory(args) -> int:
    from . import paths
    print(json.dumps(paths.inventory(), indent=1))
    return 0


def _cmd_availability(args) -> int:
    from . import registry
    doc = registry.availability(args.cohort)
    print(f"{'method':<26}{'role':<10}{'dir':<8}{'cached':>8}  rerun")
    for item in doc.values():
        print(f"{item['label']:<26}{item['role']:<10}{item['direction']:<8}"
              f"{item['cached_files']:>8}  "
              f"{'yes' if item['runnable'] else 'NO '}  {item['status']}")
    return 0


def _cmd_deeprmsd(args) -> int:
    from . import deeprmsd
    deeprmsd.inputs_for(args.cohort)
    deeprmsd.score_cohort(args.cohort, workers=args.workers, limit=args.limit)
    return 0


def _cmd_casf_inputs(args) -> int:
    from . import casf_inputs
    if args.verify:
        report = casf_inputs.verify_labels()
        print(json.dumps(report, indent=1))
        return 0 if report['ok'] else 1
    casf_inputs.build(targets=args.targets)
    return 0


def _cmd_igmodel(args) -> int:
    from . import igmodel
    ready, why = igmodel.available()
    if not ready:
        print(f'cannot re-run IGModel: {why}')
        return 1
    igmodel.score_cohort(args.cohort, workers=args.workers, limit=args.limit)
    return 0


def _cmd_gnina(args) -> int:
    from . import gnina
    ready, why = gnina.available()
    if not ready:
        print(f'cannot re-run GNINA: {why}')
        return 1
    gnina.score_cohort(args.cohort, workers=args.workers, limit=args.limit)
    return 0


def _cmd_report(args) -> int:
    from .. import evaluate
    result = evaluate.evaluate(family=args.family)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json.dumps(result, indent=1))
        print(f'\nwrote {args.output}')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='pose_ranker.baselines', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('inventory', help='per-cohort, per-family cache file counts')
    p.set_defaults(func=_cmd_inventory)

    p = sub.add_parser('availability', help='cache + rerun status per baseline')
    p.add_argument('--cohort', default='e2_405')
    p.set_defaults(func=_cmd_availability)

    p = sub.add_parser('deeprmsd', help='rebuild the DeepRMSD + Vina scores')
    p.add_argument('--cohort', default='e2_405')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=None)
    p.set_defaults(func=_cmd_deeprmsd)

    p = sub.add_parser('casf-inputs',
                       help='rebuild the CASF L2 candidate inputs from official decoys')
    p.add_argument('--targets', nargs='*', default=None)
    p.add_argument('--verify', action='store_true',
                   help='check the official RMSD files against the locked labels')
    p.set_defaults(func=_cmd_casf_inputs)

    p = sub.add_parser('igmodel', help='re-score IGModel (needs its own env)')
    p.add_argument('--cohort', default='casf_l2')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--limit', type=int, default=None)
    p.set_defaults(func=_cmd_igmodel)

    p = sub.add_parser('gnina', help='re-score GNINA 1.3 CNN (score-only)')
    p.add_argument('--cohort', default='casf_l2')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=None)
    p.set_defaults(func=_cmd_gnina)

    p = sub.add_parser('report', help='E2 table incl. every baseline')
    p.add_argument('--family', choices=('full', 'slim'), default='full')
    p.add_argument('--output', default=None)
    p.set_defaults(func=_cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
