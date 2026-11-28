"""Portable I/O adapters around the frozen research implementation."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CORE=ROOT/'runtime/core'
sys.path.insert(0,str(CORE))

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify_assets():
    for path,expected in read(ROOT/'ASSET_MANIFEST.json').items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Changed release asset: {path}')

class Features:
    """Same protein features and six-channel aptamer encoding; configurable device."""
    def __init__(self,index,device='cpu'):
        self.path=Path(index).resolve();self.index=read(self.path);self.device=device

    @lru_cache(maxsize=64)
    def protein(self,key):
        import torch
        item=self.index[key];p=Path(item['path'])
        if not p.is_absolute():p=self.path.parent/p
        if sha(p)!=item['sha256']:raise ValueError(f'Feature checksum mismatch: {key}')
        d=torch.load(p,map_location='cpu',weights_only=False)
        assert d['layer']==33 and hashlib.sha256(d['sequence'].upper().encode()).hexdigest()==key
        value=d['representation'].float()
        assert value.ndim==2 and value.shape[1]==2560 and len(value)<=1700 and torch.isfinite(value).all()
        return value

    @staticmethod
    def rna(sequence):
        import torch
        alphabet=dict(A=1,T=2,C=3,G=4,U=5)
        return torch.tensor([alphabet.get(x.upper(),0) for x in sequence],dtype=torch.long)

    def tensors(self,rows):
        import torch
        from torch.nn.utils.rnn import pad_sequence
        p=pad_sequence([self.protein(k) for k in rows.embedding_key],batch_first=True).to(self.device)
        tokens=pad_sequence([self.rna(s) for s in rows.Sequence],batch_first=True)
        a=torch.nn.functional.one_hot(tokens,num_classes=6).float().to(self.device)
        return p,a

