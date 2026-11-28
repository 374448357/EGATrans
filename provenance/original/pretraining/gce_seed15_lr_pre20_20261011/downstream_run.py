"""Unmodified pre10 classification trainer with a different pretraining checkpoint."""
import os
from pathlib import Path
import sys
import manage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(manage.TRANSFER))
import torch
import common as c
from train import downstream
from gpu_gate import exclusive_gpu


def main():
    manage.guard()
    assert c.ROOT == manage.TRANSFER
    key = sys.argv[1]
    entry, = [x for x in manage.read(ROOT / 'submissions.json')
              if x['job'] == os.environ['SLURM_JOB_ID'] and x['key'] == key]
    assert entry['stage'] == 'classification'
    assert manage.sha(entry['checkpoint']) == entry['checkpoint_sha256']
    assert manage.sha(entry['config']) == entry['config_sha256']
    assert manage.sha(Path(entry['reference']) / 'report.json') == entry['reference_sha256']
    p = manage.read(entry['config'])
    original = manage.read(ROOT / 'downstream_base.json')
    assert all(p[k] == original[k] for k in manage.FIXED)
    out = Path(entry['result'])
    out.mkdir(parents=True, exist_ok=False)
    lock = exclusive_gpu(out)
    try:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.mem_get_info()[0] >= 20 * 2**30
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
        downstream('classification', 'dual', p, out, parent=Path(entry['reference']), fold=entry['fold'])
        assert manage.sha(entry['checkpoint']) == entry['checkpoint_sha256']
    finally:
        lock.close()


if __name__ == '__main__':
    main()
