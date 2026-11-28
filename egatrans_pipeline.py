"""Small command router; no automatic training, downloads or cluster submission."""
import argparse
from pathlib import Path
import subprocess
import sys

ENTRIES={'analysis':'analysis/reproduce.py','embedding':'embedding/compute.py',
         'classification-predict':'interaction/predict.py','regression-predict':'Affinity/predict.py',
         'classification-train':'interaction/run.py','regression-train':'Affinity/run.py',
         'pretrain':'pretrain_data/run.py','md':'MD/run.py','mcts':'MCTS/run.py'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module',choices=ENTRIES)
    args,rest=parser.parse_known_args()
    entry=Path(__file__).resolve().parent/ENTRIES[args.module]
    raise SystemExit(subprocess.call([sys.executable,str(entry),*rest]))
