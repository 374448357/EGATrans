"""Task-local I/O, random seeds, optimizer scheduling and checkpoints."""
import math
import os
import random
import numpy as np
import torch
import hashlib
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

MODULE_ROOT = Path(__file__).resolve().parent
ROOT = MODULE_ROOT

def verify_assets():
    for rel, expected in read(MODULE_ROOT / "data_manifest.json").items():
        if sha(MODULE_ROOT / rel) != expected:
            raise ValueError(f"Changed task input: {rel}")

guard = verify_assets

def write(path,value):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)

def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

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
