"""Pin an isolated cache-only pilot; share immutable source inputs by link."""
import json
from pathlib import Path

import common as c


def main():
    source=c.ROOT.parent/'attention_gce_full_20261001'
    assert not (c.ROOT/'manifest.json').exists(), 'Frozen experiments are not overwritten'
    for name in ['source','inputs','features.json','native_attention.py','observer.py',
                 'benchmark_metrics.py','legacy_regression_loss.py']:
        target=c.ROOT/name
        target.symlink_to(source/name,target_is_directory=(source/name).is_dir())
    cfg=json.loads((source/'protocol.json').read_text())
    cfg.update(experiment=c.ROOT.name,source_experiment=str(source),run_epochs=3,
        new_pretraining_seeds=[21],archive_epochs=[3],
        checkpoint_policy='Archive every10 or pilot end; selected only on fixed validation subset',
        pilot_scope='Equivalence gate and same-GPU timing, then three complete training epochs')
    cfg['pretraining'].update(seed=21,validation_subset_size=1024,validation_subset_seed=20261002,
        selection='Fixed internal validation subset MSE only, every10 and pilot end; no early stop')
    cfg['limitations'] += [
        'Subset validation is not interchangeable with full validation; no downstream inference is made.',
        'Three epochs are a throughput pilot, not a completed300-epoch pretraining experiment.',
        'Scheduler still spans300 epochs; shortened pilot must not compress the warmup or cosine schedule.']
    c.write(c.ROOT/'protocol.json',cfg)
    c.write(c.ROOT/'lineage.json',dict(source=str(source),changed_files=['common.py','train.py','runner.py'],
        changes=['Retain all protein features and cache RNA integer tokens in CPU RAM',
                 'Evaluate1024 fixed internal-validation rows only; no full training evaluation',
                 'Print every epoch and separate training/evaluation/checkpoint time',
                 'Independent seed21, three-epoch pilot, unchanged300-epoch schedule'],
        unchanged=['model','targets','data splits','loss','optimizer','lr','microbatch','effective_batch','padding'],
        original_runs_untouched=[285247,285248,285249]))
    for name in ['logs','results']:
        (c.ROOT/name).mkdir(exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text())
    for path in c.ROOT.iterdir():
        if path.is_file() and path.suffix in ['.py','.json','.md','.sbatch']:
            manifest[str(path)]=c.sha(path)
    c.write(c.ROOT/'manifest.json',manifest)
    c.guard()
    print('PREPARED',c.ROOT,flush=True)


if __name__ == '__main__':
    main()
