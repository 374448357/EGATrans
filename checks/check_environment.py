"""Check actual imports, including Excel support, without running a model or using GPUs."""
import argparse
import importlib
import json
import sys

GROUPS = {
    'mcts': ['numpy', 'pandas', 'torch', 'tqdm'],
    'analysis': ['numpy', 'pandas', 'sklearn', 'openpyxl', 'matplotlib', 'Bio'],
    'model': ['numpy', 'pandas', 'sklearn', 'openpyxl', 'matplotlib', 'Bio',
              'torch', 'torchvision', 'PIL', 'esm', 'RNA', 'tqdm'],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', choices=GROUPS, default='model')
    a = p.parse_args()
    rows = {}
    for name in GROUPS[a.scope]:
        try:
            module = importlib.import_module(name)
            rows[name] = dict(status='PASS', version=getattr(module, '__version__', None), file=module.__file__)
        except Exception as exc:
            rows[name] = dict(status='FAIL', error=str(exc))
    ok = sys.version_info >= (3, 10) and all(x['status'] == 'PASS' for x in rows.values())
    print(json.dumps(dict(status='PASS' if ok else 'FAIL', python=sys.version, imports=rows), indent=2))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
