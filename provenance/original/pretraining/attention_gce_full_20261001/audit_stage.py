"""Recompute a saved pretraining stage without rerunning or altering training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
JOBS = {3: '285247', 9: '285248', 15: '285249'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main(epoch):
    torch.set_num_threads(1)
    columns = ['record_id', 'y_E', 'y_delta', 'weight']
    sources = {split: pd.read_csv(ROOT / f'inputs/pretraining_{split}.csv',
               usecols=columns, float_precision='round_trip') for split in ['train', 'validation']}
    result = dict(checked_at=datetime.now(timezone.utc).isoformat(), epoch=epoch,
                  scope='Pretraining normalized targets only, not downstream results', rows=[])
    for seed, job in JOBS.items():
        run = ROOT / 'results' / f'pretrain_dual_seed{seed}' / job
        history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines() if line.strip()]
        row, = [x for x in history if x['epoch'] == epoch]
        checkpoint = run / f'epoch_{epoch:04d}.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert saved['seed'] == seed and saved['epoch'] == epoch and saved['q'] == .7
        assert 'energy_head.weight' in saved['model']
        del saved
        entry = dict(seed=seed, job=job, checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                     epoch=epoch, training_objective=row['train_loss'], splits={})
        for split, original in sources.items():
            path = run / f'evaluation_{split}_{epoch:04d}.csv'
            frame = pd.read_csv(path, usecols=columns + ['prediction_E', 'prediction_delta'],
                                float_precision='round_trip')
            assert frame[columns].equals(original[columns]), (seed, split, 'Input identity/labels mismatch')
            measured = {}
            for head in ['E', 'delta']:
                y = frame['y_' + head].to_numpy()
                pred = frame['prediction_' + head].to_numpy()
                assert np.isfinite(pred).all() and np.isfinite(y).all()
                error = np.square(pred - y)
                m = dict(RMSE=float(np.sqrt(error.mean())), MAE=float(np.abs(pred - y).mean()),
                         Pearson=float(np.corrcoef(y, pred)[0, 1]),
                         R2=float(1 - error.sum() / np.square(y - y.mean()).sum()),
                         prediction_std=float(pred.std()), target_std=float(y.std()),
                         weighted_generalized_error=float((frame.weight.to_numpy() * np.expm1(.7 * np.log1p(error)) / .7).mean()),
                         weighted_MSE=float((frame.weight.to_numpy() * error).mean()))
                expected = row['evaluation'][split][head]
                for key, value in m.items():
                    assert np.isclose(value, expected[key], rtol=1e-9, atol=1e-12), (seed, split, head, key)
                mean = sources['train']['y_' + head].mean()
                m.update(train_mean_baseline_RMSE=float(np.sqrt(np.square(y - mean).mean())),
                         prediction_min=float(pred.min()), prediction_max=float(pred.max()))
                measured[head] = m
            entry['splits'][split] = dict(rows=len(frame), predictions=str(path),
                                          predictions_sha256=sha(path), metrics=measured)
        entry['effective_learning_check'] = all(m['R2'] > 0 and m['prediction_std'] > .05 * m['target_std']
                    for s in entry['splits'].values() for m in s['metrics'].values())
        result['rows'].append(entry)
    result['status'] = 'PASS: saved metrics and identities agree; not a learning-success claim'
    out = ROOT / 'monitoring'
    out.mkdir(exist_ok=True)
    target = out / f'epoch_{epoch:04d}_audit.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, required=True)
    main(parser.parse_args().epoch)
