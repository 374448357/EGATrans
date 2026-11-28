"""Frozen DualSeqTransformer experiments and explicit task-specific losses."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'albumin_dual_continue_20260918'
HISTORICAL = ROOT.parent/'dualseq_historical_controls_20260918'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


def guard():
    for path,digest in json.loads((ROOT/'manifest.json').read_text()).items():
        assert sha(path)==digest,path


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def output(name):
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info()
    assert free>=20*2**30,'Allocated GPU must have at least 20GiB free'
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    p=ROOT/'results'/name/os.environ['SLURM_JOB_ID']
    p.mkdir(parents=True,exist_ok=False)
    write(p/'device.json',dict(name=torch.cuda.get_device_name(),free_GiB=free/2**30,
        total_GiB=total/2**30,torch_version=torch.__version__))
    return p


def save(path,model,optimizer,scheduler,epoch,extra=None):
    value=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        epoch=epoch,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        numpy_rng=np.random.get_state(),python_rng=random.getstate())
    value.update(extra or {})
    tmp=Path(str(path)+'.tmp')
    torch.save(value,tmp)
    os.replace(tmp,path)


def digest_state(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def scheduler(optimizer,steps,lr,warmup_ratio=.1,minimum=1e-6):
    warmup=max(1,int(steps*warmup_ratio))
    def factor(step):
        if step<warmup:
            return max(minimum/lr,(step+1)/warmup)
        progress=min(1.,(step-warmup)/max(1,steps-warmup))
        return max(minimum/lr,.5*(1+math.cos(math.pi*progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer,factor)


class Features:
    def __init__(self):
        self.index=json.loads((ROOT/'features.json').read_text())
        self.verified=set()

    @lru_cache(maxsize=None)
    def protein(self,key):
        item=self.index[key]
        if key not in self.verified:
            assert sha(item['path'])==item['sha256']
            self.verified.add(key)
        d=torch.load(item['path'],map_location='cpu',weights_only=False)
        assert d['layer']==33 and hashlib.sha256(d['sequence'].upper().encode()).hexdigest()==key
        value=d['representation'].float()
        assert value.ndim==2 and value.shape[1]==2560 and len(value)<=1700 and torch.isfinite(value).all()
        return value

    @lru_cache(maxsize=None)
    def rna(self, sequence):
        alphabet=dict(A=1,T=2,C=3,G=4,U=5)
        return torch.tensor([alphabet.get(x.upper(),0) for x in sequence],dtype=torch.long)

    def prime(self, frames):
        started=time.perf_counter()
        keys=sorted({key for frame in frames.values() for key in frame.embedding_key})
        sequences=sorted({seq for frame in frames.values() for seq in frame.Sequence})
        protein_bytes=sum(self.protein(key).numel()*4 for key in keys)
        token_bytes=sum(self.rna(seq).numel()*8 for seq in sequences)
        return dict(proteins=len(keys),unique_sequences=len(sequences),
            protein_tensor_MiB=protein_bytes/2**20,rna_tensor_MiB=token_bytes/2**20,
            seconds=time.perf_counter()-started,
            memory_note='Tensor payload only; excludes Python objects, dataframes and allocator overhead')

    def tensors(self,rows):
        p=pad_sequence([self.protein(k) for k in rows.embedding_key],batch_first=True).cuda()
        tokens=[self.rna(seq) for seq in rows.Sequence]
        a=torch.nn.functional.one_hot(pad_sequence(tokens,batch_first=True),num_classes=6).float().cuda()
        return p,a


def measure(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    assert np.isfinite(y).all() and np.isfinite(p).all()
    return dict(RMSE=float(np.sqrt(np.square(y-p).mean())),
        Pearson=float(np.corrcoef(y,p)[0,1]) if y.std()>1e-12 and p.std()>1e-12 else None,
        R2=float(1-np.square(y-p).sum()/np.square(y-y.mean()).sum()) if y.std()>1e-12 else None,
        prediction_std=float(p.std()),target_std=float(y.std()))


def healthy(measured):
    return all(measured[split][head]['R2'] is not None and measured[split][head]['R2']>0 and
        measured[split][head]['prediction_std']>.05*measured[split][head]['target_std']
        for split in ['train','validation'] for head in ['E','delta'])
