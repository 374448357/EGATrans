"""One seed and one CUDA training process per allocation."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import torch
import common as c
from train import pretrain
from verify_speed import check


def exclusive_gpu(out):
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    context = torch.zeros(1, device='cuda')
    own = str(os.getpid())
    deadline = time.monotonic() + 60
    lock = None
    while True:
        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                       '--format=csv,noheader,nounits'], text=True)
        records = [[x.strip() for x in row] for row in csv.reader(raw.splitlines())]
        mine = [row for row in records if len(row) == 3 and row[1] == own]
        assert len(mine) == 1, 'Cannot prove which physical GPU belongs to this process'
        gpu = mine[0][0]
        others = [row for row in records if row[0] == gpu and row[1] != own]
        if not others:
            lock = open('/tmp/egatrans_training_' + gpu + '.lock', 'a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                raise RuntimeError('Another guarded training holds the allocated GPU')
            info = dict(uuid=gpu, pid=int(own), hostname=os.uname().nodename,
                        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                        other_compute_processes=others, gpu=torch.cuda.get_device_name(),
                        timestamp=time.time())
            c.write(out / 'gpu_exclusivity.json', info)
            print('GPU_EXCLUSIVE', json.dumps(info), flush=True)
            del context
            return lock
        c.write(out / 'waiting_for_gpu.json', dict(uuid=gpu, other_compute_processes=others, timestamp=time.time()))
        print('WAIT_GPU_BUSY', json.dumps(dict(uuid=gpu, others=others)), flush=True)
        if time.monotonic() >= deadline:
            raise RuntimeError('Allocated physical GPU is occupied; no model was started on it')
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['verify','pilot'])
    parser.add_argument('seed', type=int, choices=[21])
    args = parser.parse_args()
    c.guard()
    protocol = json.loads((c.ROOT / 'protocol.json').read_text())
    protocol['pretraining']['seed'] = args.seed
    name = args.stage + '_pretrain_dual_seed' + str(args.seed)
    if args.stage == 'pilot':
        verified=c.ROOT/'results'/('verify_pretrain_dual_seed'+str(args.seed))/os.environ['SLURM_JOB_ID']/'VERIFIED.json'
        evidence=json.loads(verified.read_text())
        assert evidence['manifest_sha256']==c.sha(c.ROOT/'manifest.json')
        assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
        assert not torch.are_deterministic_algorithms_enabled()
    out = c.ROOT / 'results' / name / os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True, exist_ok=False)
    gpu_lock = exclusive_gpu(out)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    c.write(out / 'device.json', dict(name=torch.cuda.get_device_name(),
            torch_version=torch.__version__, free_GiB=torch.cuda.mem_get_info()[0] / 2**30))
    if args.stage == 'verify':
        check(protocol,out)
        c.write(out/'VERIFIED.json',dict(status='PASS',manifest_sha256=c.sha(c.ROOT/'manifest.json')))
        gpu_lock.close()
        return
    result = pretrain('dual', protocol, out, smoke=False)
    inventory = [dict(path=str(p), sha256=c.sha(p), bytes=p.stat().st_size) for p in sorted(out.glob('*.pt'))]
    c.write(out / 'checkpoint_inventory.json', dict(seed=args.seed, checkpoints=inventory,
            selected_epoch=result['selected_epoch'], loss=protocol['pretraining']['loss'],
            selected_meets_learning_criteria=result['selected_meets_learning_criteria']))
    gpu_lock.close()


if __name__ == '__main__':
    main()
