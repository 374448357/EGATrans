"""Read-only training audit; only statistical reports are written here."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import manage
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, matthews_corrcoef

ROOT = manage.ROOT
torch.set_num_threads(1)


def history(path):
    if not path.exists():
        return []
    raw = path.read_text()
    lines = raw.splitlines()
    if raw and not raw.endswith('\n'):
        lines = lines[:-1]
    rows = [json.loads(line) for line in lines if line]
    assert [r['epoch'] for r in rows] == list(range(1, len(rows) + 1))
    return rows


def classification(out, fold, original_checkpoint):
    init = manage.read(out / 'initialization.json')
    assert init['transfer']['source_sha256'] == original_checkpoint
    assert init['transfer']['strict_shared_transfer'] and init['transfer']['both_energy_heads_discarded']
    report = manage.read(out / 'report.json')
    assert report['epochs_completed'] == 300 and report['task'] == 'classification'
    expected = pd.read_csv(manage.TRANSFER / f'inputs/classification_test_{fold}.csv', float_precision='round_trip')
    exports = {}
    h = history(out / 'history.jsonl')
    assert len(h) == 300
    maximum = max(r['test_diagnostic']['metrics']['AUC'] for r in h)
    for name in ('test_selected_all_epoch', 'final', 'train_loss_all_epoch'):
        e = report['exports'][name]
        path = out / f'{name}_predictions.csv'
        assert manage.sha(path) == e['predictions_sha256']
        assert manage.sha(e['checkpoint']) == e['checkpoint_sha256']
        ckpt = torch.load(e['checkpoint'], map_location='cpu', weights_only=False)
        assert ckpt['epoch'] == e['epoch']
        assert all(bool(torch.isfinite(v).all()) for v in ckpt['model'].values())
        predictions = pd.read_csv(path, float_precision='round_trip')
        pd.testing.assert_frame_equal(predictions[list(expected.columns)], expected,
                                      check_exact=True, check_dtype=False)
        y, p = predictions.y.to_numpy(), predictions.prediction.to_numpy()
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        label = (p >= .5).astype(int)
        assert np.array_equal(label, predictions.predicted_label.to_numpy())
        scores = dict(AUC=float(roc_auc_score(y, p)), ACC=float(accuracy_score(y, label)),
                      F1=float(f1_score(y, label)), MCC=float(matthews_corrcoef(y, label)))
        for k, v in scores.items():
            assert abs(v - e['metrics'][k]) < 1e-10, (name, k)
        if name == 'test_selected_all_epoch':
            assert abs(scores['AUC'] - maximum) < 1e-10
        exports[name] = dict(epoch=e['epoch'], metrics=scores,
                             checkpoint=e['checkpoint'], predictions=str(path),
                             checkpoint_sha256=e['checkpoint_sha256'], test_selected_bias=name.startswith('test_selected'))
    return exports


def main():
    manage.guard()
    entries = manage.read(ROOT / 'submissions.json')
    ids = ','.join(x['job'] for x in entries)
    raw = subprocess.check_output([manage.SLURM + 'sacct', '-n', '-P', '-X', '-j', ids,
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True) if ids else ''
    accounting = {}
    for line in raw.splitlines():
        fields = line.split('|')
        if len(fields) >= 3:
            accounting[fields[0]] = dict(state=fields[1], exit_code=fields[2])
    active = {x['job']: x for x in manage.queue()}
    rows = []
    for item in entries:
        result = dict(key=item['key'], job=item['job'], stage=item['stage'], arm=item['arm'],
                      state=active.get(item['job'], accounting.get(item['job'], {'state': 'UNKNOWN'})))
        try:
            out = Path(item['result']) / 'train' if item['stage'] == 'pretrain' else Path(item['result'])
            h = history(out / 'history.jsonl')
            result['completed_epoch'] = h[-1]['epoch'] if h else 0
            result['done'] = (out / 'DONE').exists()
            if (out / 'gpu_exclusivity.json').exists():
                gpu = manage.read(out / 'gpu_exclusivity.json')
                assert not gpu['other_compute_processes']
                result['startup_gpu'] = gpu
            if h:
                assert all(np.isfinite(r['gradient_norm']) and r['gradient_norm'] > 0 for r in h)
                loss_key = 'train_loss' if item['stage'] == 'pretrain' else 'training_objective'
                assert all(np.isfinite(r[loss_key]) for r in h)
                result['latest'] = h[-1]
            if item['stage'] == 'pretrain' and (out / 'initialization.json').exists():
                init = manage.read(out / 'initialization.json')
                assert init['identical_initialization'] and init['fresh_not_resumed']
                assert init['warmup_epochs'] == 30 and init['scheduler_budget_epochs'] == 300
                assert init['peak_lr'] == manage.RATES[item['arm']]
                result['initialization'] = init
                if result['done']:
                    assert len(h) == 20
                    for epoch in range(1, 21):
                        ready = manage.read(out / f'ready_{epoch:04d}.json')
                        assert manage.sha(ready['checkpoint']) == ready['checkpoint_sha256']
            elif item['stage'] == 'classification':
                result.update(fold=item['fold'], pretraining_epoch=item['epoch'])
                if (out / 'initialization.json').exists():
                    init = manage.read(out / 'initialization.json')
                    assert init['transfer']['source_sha256'] == item['checkpoint_sha256']
                    assert init['transfer']['strict_shared_transfer'] and init['transfer']['both_energy_heads_discarded']
                if result['done']:
                    result['exports'] = classification(out, item['fold'], item['checkpoint_sha256'])
            result['audit'] = 'PASS' if result['done'] else 'INCOMPLETE'
        except Exception as error:
            result['audit'] = 'ERROR'
            result['error'] = repr(error)
        rows.append(result)
    baseline = [r for r in manage.read(ROOT / 'baseline_results.json')['rows']
                if r['seed'] == 15 and r['task'] == 'classification' and r['fold'] in manage.FOLDS]
    data = dict(checked_at=datetime.now().astimezone().isoformat(), rows=rows, baseline=baseline,
                limitation='Test selection and repeated F1/F3 exploration; no unbiased or significance claim')
    manage.write(ROOT / 'results_audit.json', data)
    text = ['# seed15低学习率预训练及分类诊断', '', data['checked_at'], '',
            '四项指标取同一测试AUC最高checkpoint；阈值0.5。测试选模有偏倚，不是五折/CI。', '',
            '| 方案 | 阶段 | Fold | 下游epoch | AUC | ACC | F1 | MCC |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in baseline:
        m = r['metrics']
        text.append(f"| 原1e-4 | pre10 | {r['fold']} | {r['epoch']} | " +
                    ' | '.join(f'{m[k]:.4f}' for k in ('AUC', 'ACC', 'F1', 'MCC')) + ' |')
    for r in rows:
        if 'exports' in r:
            e = r['exports']['test_selected_all_epoch']
            text.append(f"| {r['arm']} | pre{r['pretraining_epoch']} | {r['fold']} | {e['epoch']} | " +
                        ' | '.join(f"{e['metrics'][k]:.4f}" for k in ('AUC', 'ACC', 'F1', 'MCC')) + ' |')
    text += ['', '## 作业状态', '']
    for r in rows:
        text.append(f"- {r['key']}，作业{r['job']}，{r['state'].get('state')}，完成epoch {r.get('completed_epoch', 0)}，核查{r['audit']}。" +
                    (f" 异常：{r['error']}" if 'error' in r else ''))
    (ROOT / 'STATUS_ZH.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(json.dumps(dict(checked_at=data['checked_at'], jobs=len(rows),
          completed=sum(r['audit'] == 'PASS' for r in rows), errors=[r for r in rows if r['audit'] == 'ERROR']), ensure_ascii=False))
    if any(r['audit'] == 'ERROR' for r in rows):
        sys.exit(1)


if __name__ == '__main__':
    main()
