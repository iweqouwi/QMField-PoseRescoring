#!/usr/bin/env python3
"""Rebuild MANIFEST.sha256 from the files actually present.

    python scripts/build_manifest.py [--root PATH] [--check]

Excludes ``.git/``, ``MANIFEST.sha256`` itself, Python bytecode, virtual
environments and run outputs.  ``--check`` verifies instead of writing.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

EXCLUDE_DIRS = {'.git', '__pycache__', '.venv', 'venv', 'runs', 'state', 'vendor',
                '.pytest_cache', '.mypy_cache'}
EXCLUDE_NAMES = {'MANIFEST.sha256'}
EXCLUDE_SUFFIXES = {'.pyc', '.pyo'}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def iter_files(root: Path):
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if path.name in EXCLUDE_NAMES or path.suffix in EXCLUDE_SUFFIXES:
            continue
        yield path, rel


def build(root: Path) -> str:
    lines = [f'{sha256(path)}  {rel.as_posix()}' for path, rel in iter_files(root)]
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    root = args.root.resolve()

    blob = build(root)
    manifest = root / 'MANIFEST.sha256'
    if args.check:
        current = manifest.read_text() if manifest.is_file() else ''
        if current == blob:
            print(f'MANIFEST.sha256 up to date ({len(blob.splitlines())} files)')
            return 0
        print('MANIFEST.sha256 is stale; run scripts/build_manifest.py')
        return 1
    manifest.write_text(blob)
    print(f'wrote {manifest} ({len(blob.splitlines())} files)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
