"""Freeze full-data GCE runs with the same AttentionDecoder and optimizer recipe."""
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'attention_gce_iptm_20261001'
MSE_PARENT = ROOT.parent / 'dual_pretrain_checkpoints_20260928'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    assert (ROOT/'DATA_READY').exists(), 'The full-source data audit must finish before training'
    assert not (ROOT/'manifest.json').exists(), 'Never refreeze a running experiment'
    data = json.loads((ROOT/'data_audit.json').read_text())
    assert data['status']=='PASS' and not data['unresolved'] and data['source_unchanged']
    assert data['resolved_parent_count']==1400 and data['proteins']>1
    assert sha(data['source'])==data['source_sha256']
    for p,digest in json.loads((PARENT/'manifest.json').read_text()).items():
        assert sha(p)==digest,p
    names=['train.py','model.py','native_attention.py','common.py','observer.py',
           'benchmark_metrics.py','legacy_regression_loss.py','losses.py','test_losses.py','runner.py']
    copied={}
    for name in names:
        assert not (ROOT/name).exists(),name
        shutil.copy2(PARENT/name, ROOT/name)
        copied[name]=dict(source=str(PARENT/name),sha256=sha(ROOT/name))
    shutil.copytree(PARENT/'source',ROOT/'source',ignore=shutil.ignore_patterns('__pycache__'))
    previous=json.loads((PARENT/'protocol.json').read_text())
    protocol=dict(experiment=ROOT.name,architecture=previous['architecture'],
        scope='All 1400 source pairs in muta_data_1700.csv; matched Raw E/delta, no ipTM threshold subset',
        source_experiment=str(PARENT), mse_reference=str(MSE_PARENT),
        pretraining=previous['pretraining'],new_pretraining_seeds=[3,9,15],
        archive_epochs=list(range(10,301,10)),requested_energy_heads=['delta','E'],
        initialization='Independent random initialization per seed, never resume albumin or MSE weights',
        features='Same frozen native ESM2 layer33 residue embeddings; RNA one-hot encoding unchanged',
        targets='Same E/delta definitions: paired mutant minus WT, same-sequence means, source-pair minmax; no log10',
        input_counts={k:data[k] for k in ['raw_source_rows','resolved_parent_count','raw_paired_observations',
            'excluded_exact_pair_observations','normalized_unique_rows','proteins','train_rows','validation_rows']},
        confidence_weight_counts=data['confidence_weight_counts'],split=data['split'],
        downstream_submitted=False,
        checkpoint_policy='Every10 epochs (30 stages), minimum pretraining-validation mean head MSE, and last',
        mathematical_name='ipTM-weighted generalized regression error; not categorical GCE',
        limitations=[
            'Compared with 280743, both data scope and loss change; this is not an isolated loss ablation against that albumin-only run.',
            'Matched Raw complex total energy differences are not measured binding affinity or binding free-energy differences.',
            'Parent-wise minmax labels are relative within source pairs, not a common absolute energy scale.',
            'Only exact protein/RNA pairs from downstream benchmarks are excluded; shared proteins and related variants are allowed.',
            'Historical padding, pooling, attention direction and encoder features remain unchanged.',
            'The original manuscript categorical probability-GCE equation is not this continuous regression formula.',
            'No original classification-GCE label-noise theorem is claimed for this regression loss.',
            'Training completion or decreasing loss does not establish useful representations or downstream improvements.',
            'Source sequences are reconciled with saved Chai inputs and Raw scan order; no new sequence search or energy computation is run.'
        ])
    write(ROOT/'protocol.json',protocol)
    lineage=dict(unchanged_copies=copied, data_source=data['source'],data_source_sha256=data['source_sha256'],
                 original_data_unchanged=True,
                 loss_only_training_source_diff_from_MSE=''.join(difflib.unified_diff(
                     (MSE_PARENT/'train.py').read_text().splitlines(True),
                     (ROOT/'train.py').read_text().splitlines(True),fromfile='MSE train.py',tofile='GCE train.py')))
    write(ROOT/'source_lineage.json',lineage)
    for p in ROOT.glob('*.py'): ast.parse(p.read_text(),filename=str(p))
    subprocess.check_call(['bash','-n',str(ROOT/'run.sbatch')])
    frozen=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and 'logs' not in p.parts and p.name!='preparation_submission.json']
    write(ROOT/'manifest.json',{str(p):sha(p) for p in frozen})
    print('FROZEN_FULL_DATA',json.dumps(protocol['input_counts']),flush=True)


if __name__=='__main__':
    main()
