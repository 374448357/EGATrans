"""Bounded, independently registered pretraining and transfer jobs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
FULL = ROOT.parent / 'attention_gce_full_20261001'
FAST = ROOT.parent / 'attention_gce_speed_20261002'
CACHE = ROOT.parent / 'attention_gce_cached_20261002'
CONTROL = ROOT.parent / 'gce_pre10_three_seed_cv_20261011'
TRANSFER = ROOT / 'downstream'
SLURM = '/opt/gridview/slurm/bin/'
RATES = {'lr2e5': 2e-5, 'lr1e5': 1e-5}
STAGES = (3, 5, 10, 20)
FOLDS = (1, 3)
FILES = ('train.py', 'model.py', 'common.py', 'native_attention.py',
         'diagnostic_model.py', 'diagnostic_epoch.py', 'observer.py',
         'benchmark_metrics.py', 'legacy_regression_loss.py', 'features.json', 'gpu_gate.py')
FIXED = ('classification', 'regression', 'downstream_lr', 'diagnostic_options',
         'observers', 'features', 'classification_split', 'regression_split')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def guard(manifest=None):
    for path, digest in read(manifest or ROOT / 'manifest.json').items():
        assert sha(path) == digest, path


def protocol_for(original, arm):
    p = copy.deepcopy(original)
    p['pretraining'].update(seed=15, lr=RATES[arm], archive_every=1)
    assert p['pretraining']['epochs'] == 300
    assert p['pretraining']['warmup'] == .1
    p['execution'] = dict(stop_after_epoch=20, scheduler_budget_epochs=300,
                          scheduler_minimum_lr=1e-6, fresh_initialization=True,
                          stage_checkpoints=list(range(1, 21)), transfer_epochs=list(STAGES),
                          transfer_folds=list(FOLDS), arm=arm, seed=15,
                          fixed_budget_not_early_stopping=True)
    return p


def prepare():
    if (ROOT / 'manifest.json').exists():
        guard()
        print('ALREADY_PREPARED')
        return
    assert not (ROOT / 'submissions.json').exists()
    guard(FAST / 'manifest.json')
    guard(CONTROL / 'manifest.json')
    original = read(FULL / 'protocol.json')
    for name in ('logs', 'results', 'configs', 'references', 'downstream'):
        (ROOT / name).mkdir(exist_ok=True)
    for name in FILES:
        shutil.copy2(CONTROL / name, TRANSFER / name)
    shutil.copytree(CONTROL / 'source', TRANSFER / 'source', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (TRANSFER / 'inputs').mkdir(exist_ok=True)
    for fold in FOLDS:
        for split in ('train', 'test'):
            name = f'classification_{split}_{fold}.csv'
            shutil.copy2(CONTROL / 'inputs' / name, TRANSFER / 'inputs' / name)
    write(ROOT / 'downstream_base.json', read(CONTROL / 'configs/s15_classification_f1.json'))
    write(ROOT / 'baseline_results.json', read(CONTROL / 'results_audit.json'))
    for arm in RATES:
        write(ROOT / 'configs' / f'{arm}.json', protocol_for(original, arm))
    write(ROOT / 'plan.json', dict(seed=15, rates=RATES, stages=STAGES, folds=FOLDS,
          pretraining_jobs=2, downstream_jobs=16, max_active_downstream=2,
          baseline='Full-data seed15/pre10, same existing classification F1 and F3',
          limits='Test-selected exploratory diagnostics; no new fivefold or CI',
          allowed_changes=['pretraining peak lr', 'archive every epoch', 'stop at epoch20'],
          unchanged=['architecture', 'data', 'loss', 'AdamW', 'batch', 'weight decay',
                     'scheduler horizon 300', 'warmup 30', 'minimum lr 1e-6', 'downstream']))
    paths = [p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.suffix != '.pyc']
    paths += [FULL / 'protocol.json', FAST / 'manifest.json', CACHE / 'manifest.json']
    paths += [CACHE / f'inputs/pretraining_{s}.csv' for s in ('train', 'validation')]
    write(ROOT / 'manifest.json', {str(p): sha(p) for p in paths})
    write(TRANSFER / 'manifest.json', read(ROOT / 'manifest.json'))
    write(ROOT / 'submissions.json', [])
    print('PREPARED: two fresh seed15 pretraining jobs, 16 fixed-stage classification diagnostics')


def queue():
    raw = subprocess.check_output([SLURM + 'squeue', '-h', '-u', 'yangxing',
                                   '-o', '%i|%j|%T|%N'], text=True)
    return [dict(zip(('job', 'name', 'state', 'node'), line.split('|')))
            for line in raw.splitlines() if line]


def submit_one(ledger, row):
    key = row['key']
    assert key not in {x['key'] for x in ledger}
    script = ROOT / ('pretrain.sbatch' if row['stage'] == 'pretrain' else 'downstream.sbatch')
    command = [SLURM + 'sbatch', '--parsable', '--hold', '--job-name=g15lr_' + key,
               str(script), key]
    intent = dict(row, command=command)
    write(ROOT / 'dispatch_intent.json', intent)
    response = subprocess.run(command, capture_output=True, text=True)
    write(ROOT / 'dispatch_response.json', dict(intent=intent, returncode=response.returncode,
                                               stdout=response.stdout, stderr=response.stderr))
    assert response.returncode == 0, response.stderr
    job = response.stdout.strip().split(';')[0]
    assert job.isdigit(), 'Ambiguous submission; reconcile intent, never blindly retry'
    item = dict(row, job=job, released=False, result=str(ROOT / 'results' / key / job))
    ledger.append(item)
    write(ROOT / 'submissions.json', ledger)
    subprocess.run([SLURM + 'scontrol', 'release', job], check=True)
    item['released'] = True
    write(ROOT / 'submissions.json', ledger)
    (ROOT / 'dispatch_intent.json').unlink()
    print('SUBMITTED', key, job, flush=True)


def reference(ledger, arm, epoch):
    rows = [x for x in ledger if x['stage'] == 'pretrain' and x['arm'] == arm]
    if not rows:
        return None
    parent = Path(rows[0]['result']) / 'train'
    ready = parent / f'ready_{epoch:04d}.json'
    if not ready.exists():
        return None
    r = read(ready)
    path = Path(r['checkpoint'])
    assert r['epoch'] == epoch and r['seed'] == 15
    assert sha(path) == r['checkpoint_sha256']
    history = [json.loads(s) for s in (parent / 'history.jsonl').read_text().splitlines()]
    assert any(x['epoch'] == epoch and x['checkpoint_sha256'] == r['checkpoint_sha256'] for x in history)
    import torch
    torch.set_num_threads(1)
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert (state['epoch'], state['seed'], state['mode'], state['q']) == (epoch, 15, 'dual', .7)
    assert state['protocol'] == read(ROOT / 'configs' / f'{arm}.json')
    assert state['scheduler']['last_epoch'] == epoch * 8459
    assert all(bool(torch.isfinite(v).all()) for v in state['model'].values())
    ref = ROOT / 'references' / f'{arm}_e{epoch}'
    ref.mkdir(exist_ok=True)
    report = dict(selected_checkpoint=str(path), checkpoint_sha256=r['checkpoint_sha256'],
                  selected_epoch=epoch, selected_meets_learning_criteria=r['learning_criteria'],
                  fixed_stage_reference=True, selection='predeclared epoch, not validation optimum',
                  source_pretraining_job=rows[0]['job'])
    if (ref / 'report.json').exists():
        assert read(ref / 'report.json') == report
    else:
        write(ref / 'report.json', report)
        (ref / 'DONE').touch()
    return ref, report


def dispatch(mode):
    import fcntl
    with (ROOT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        assert not (ROOT / 'dispatch_intent.json').exists(), 'Reconcile outstanding intent first'
        ledger = read(ROOT / 'submissions.json')
        assert all(x['released'] for x in ledger), 'Reconcile release before submitting'
        live = queue()
        registered = {x['job'] for x in ledger}
        assert not [x for x in live if x['name'].startswith('g15lr_') and x['job'] not in registered]
        if mode == 'submit-pretraining':
            for arm in RATES:
                if not any(x['key'] == 'p_' + arm for x in ledger):
                    submit_one(ledger, dict(key='p_' + arm, stage='pretrain', arm=arm,
                                           config=str(ROOT / 'configs' / f'{arm}.json')))
            return
        active = {x['job'] for x in live}
        slots = 2 - sum(x['stage'] == 'classification' and x['job'] in active for x in ledger)
        for epoch in STAGES:
            for arm in RATES:
                for fold in FOLDS:
                    key = f'{arm}_e{epoch}_c{fold}'
                    if slots <= 0:
                        print('ACTIVE_DOWNSTREAM_LIMIT'); return
                    if any(x['key'] == key for x in ledger):
                        continue
                    ready = reference(ledger, arm, epoch)
                    if ready is None:
                        continue
                    ref, report = ready
                    base = read(ROOT / 'downstream_base.json')
                    p = copy.deepcopy(base)
                    p.update(study_type='seed15_pretraining_lr_only', fold=fold, study_fold=fold,
                             fixed_pretraining_epoch=epoch, fixed_pretraining_epochs=list(STAGES),
                             current_weight=report['selected_checkpoint'], pretraining_lr=RATES[arm],
                             total_tasks=16, max_active_new_jobs=2,
                             current_changes='Only fixed pretraining checkpoint; frozen downstream training')
                    assert all(p[k] == base[k] for k in FIXED)
                    config = ROOT / 'configs' / f'{key}.json'
                    write(config, p)
                    submit_one(ledger, dict(key=key, stage='classification', arm=arm,
                               seed=15, epoch=epoch, fold=fold, config=str(config), config_sha256=sha(config),
                               reference=str(ref), reference_sha256=sha(ref / 'report.json'),
                               checkpoint=report['selected_checkpoint'], checkpoint_sha256=report['checkpoint_sha256']))
                    slots -= 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'submit-pretraining', 'poll', 'status'])
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'status':
        print(json.dumps(dict(registered=read(ROOT / 'submissions.json'), live=queue()), indent=2))
    else:
        dispatch(args.mode)
