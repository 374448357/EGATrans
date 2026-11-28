"""Frozen experiment inputs, provenance, losses, and metrics."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
BASE = PROJECT / 'review/baseline_reproduction'
REG = PROJECT / 'review/table2_regression_cv_20260916'
METRICS = dict(classification=['AUC', 'ACC', 'F1', 'MCC'],
               regression=['RMSE', 'MAE', 'Pearson', 'C_index'])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def canonical(value, rna=False):
    value = ''.join(str(value).upper().split())
    return value.replace('T', 'U') if rna else value


def key(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def guard():
    for path, digest in json.loads((ROOT / 'manifest.json').read_text()).items():
        assert sha(path) == digest, path


def output(stage, task, fold):
    path = ROOT / 'results' / stage / task / ('fold_%s' % fold) / os.environ['SLURM_JOB_ID']
    path.mkdir(parents=True, exist_ok=False)
    return path


def finish(out, report):
    guard()
    write(out / 'report.json', report)
    write(out / 'result_manifest.json', {p.name: sha(p) for p in out.iterdir() if p.is_file()})
    (out / 'DONE').touch()
    print('DONE', out, flush=True)


def robust_error(error, q=.7):
    """Generalized regression error, NOT categorical probability GCE."""
    import torch
    return torch.log1p(error) if q == 0 else torch.expm1(q * torch.log1p(error)) / q


def metrics(task, y, score, weight=None):
    y, score = np.asarray(y, float), np.asarray(score, float)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    assert np.isfinite(y).all() and np.isfinite(score).all() and w.sum() > 0
    mass = w.sum()
    if task == 'classification':
        pred = score >= .5
        pos = y == 1
        tp, fp = w[pos & pred].sum(), w[~pos & pred].sum()
        tn, fn = w[~pos & ~pred].sum(), w[pos & ~pred].sum()
        denom = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        return dict(AUC=float(roc_auc_score(y, score, sample_weight=w)) if w[pos].sum() and w[~pos].sum() else None,
            ACC=float((tp+tn)/mass), F1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,
            MCC=float((tp*tn-fp*fn)/denom) if denom else 0.)
    error = score-y
    a, b = y-np.dot(w,y)/mass, score-np.dot(w,score)/mass
    denom = np.sqrt(np.dot(w,a*a)*np.dot(w,b*b))
    eligible = y[:,None] > y[None,:]
    concordance = (score[:,None] > score[None,:]).astype(float) + .5*(score[:,None] == score[None,:])
    pairs = float(w @ eligible.astype(float) @ w)
    return dict(RMSE=float(np.sqrt(np.dot(w,error*error)/mass)), MAE=float(np.dot(w,np.abs(error))/mass),
        Pearson=float(np.dot(w,a*b)/denom) if denom else None,
        C_index=float(w @ (concordance*eligible) @ w / pairs) if pairs else None)
