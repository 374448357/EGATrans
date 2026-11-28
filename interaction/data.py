"""Protein feature loading, aptamer encoding and padding masks."""
from functools import lru_cache
import hashlib
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from interaction.utils import read, sha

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

def length_mask(lengths, width, device):
    lengths = torch.as_tensor(lengths, device=device)
    assert lengths.ndim == 1 and bool(((lengths > 0) & (lengths <= width)).all())
    return torch.arange(width, device=device)[None, :] >= lengths[:, None]

def batch_tensors(features, rows):
    protein, aptamer = features.tensors(rows)
    amask = length_mask(rows.Sequence.str.len().tolist(), aptamer.shape[1], aptamer.device)
    lengths = [len(features.protein(key)) for key in rows.embedding_key]
    pmask = length_mask(lengths, protein.shape[1], protein.device)
    return protein, aptamer, amask, pmask

def pooled_features(fused, mask=None):
    if mask is None:
        return fused.mean(dim=0)
    valid = (~mask).transpose(0, 1).unsqueeze(-1).to(fused.dtype)
    return (fused * valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1)

def mixed_mask(mask, permutation, lam):
    if lam == 1:
        return mask
    if lam == 0:
        return mask[permutation]
    return mask & mask[permutation]

import torch.nn.functional as F
CHAR_RNA_SET = {'A': 1, 'T': 2, 'C': 3, 'G': 4, 'U': 5, 'a': 1, 't': 2, 'c': 3, 'g': 4, 'u': 5, 'N': 0, '_': 0, '-': 0, 'B': 0}
CHAR_RNA_SET_LEN = 6

def seq_to_onehot(sequences):
    tensors = [
        torch.tensor([CHAR_RNA_SET.get(ch, CHAR_RNA_SET["N"]) for ch in seq], dtype=torch.long)
        for seq in sequences
    ]
    padded = pad_sequence(tensors, batch_first=True, padding_value=CHAR_RNA_SET["N"])
    # padded已经是张量，直接转换dtype并应用one_hot，无需再次使用torch.tensor()
    sequence_onehot = F.one_hot(padded.to(torch.long), num_classes=CHAR_RNA_SET_LEN).float()
    return sequence_onehot
