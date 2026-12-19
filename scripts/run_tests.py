r"""Run unittest against this checkout, preserving an explicit workbench snapshot.

Direct venv: python scripts/run_tests.py --pattern test_numerics.py
Workbench: tools\hw2.ps1 module scripts.run_tests --pattern test_numerics.py
"""
import argparse
import importlib
import os
from pathlib import Path
import sys
import unittest


def configure_source():
    repo = Path(__file__).resolve().parents[1]
    snapshots = [Path(p).resolve() for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                 if p and Path(p).resolve().parent == Path('/opt/hw2/snapshots')]
    source = snapshots[0] if snapshots else repo / 'src'
    if not (source / 'hw2_dexhand/__init__.py').is_file():
        raise RuntimeError(f'Expected HW2 source is missing: {source}')
    # Tests import `scripts.*`; a direct `python scripts/run_tests.py` puts scripts/, not the repo, on sys.path.
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    sys.path.insert(0, str(source))
    package = importlib.import_module('hw2_dexhand')
    location = Path(package.__file__).resolve()
    if source not in location.parents:
        raise RuntimeError(f'Already imported wrong HW2 package: {location}; expected {source}')
    return repo, source, location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern', default='test_*.py')
    args = parser.parse_args()
    repo, source, location = configure_source()
    print(f'[tests] source: {source}\n[tests] actual import: {location}', flush=True)
    suite = unittest.defaultTestLoader.discover(str(repo / 'tests'), pattern=args.pattern)
    if not suite.countTestCases():
        raise RuntimeError(f'No tests matched {args.pattern}')
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
