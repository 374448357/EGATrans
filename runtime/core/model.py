"""Native AttentionDecoder shared trunk with one or two independent energy heads."""
import sys
import torch
from torch import nn
import common as c
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'source/historical'))
from utils import init_weights
from diagnostic_model import DiagnosticAttentionDecoder as DualSeqAttentionDecoder


def backbone(options=None):
    model=DualSeqAttentionDecoder(d_model=256,nhead=8,num_encoder_layers=3,dim_feedforward=256,num_classes=1,max_len=1700)
    init_weights(model)
    model.configure(options)
    assert sum(p.numel() for p in model.parameters())==3863297
    return model


class EnergyModel(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.shared=backbone()
        self.mode=mode
        if mode=='dual':
            self.energy_head=nn.Linear(256,1)
            init_weights(self.energy_head)

    def forward(self,protein,aptamer):
        delta,_,fused=self.shared(aptamer,protein)
        result={'delta':delta.flatten()}
        if self.mode=='dual':
            result['E']=self.energy_head(fused.mean(dim=0)).flatten()
        return result


def transfer(model,path):
    fresh={k:v.detach().clone() for k,v in model.fc.state_dict().items()}
    saved=torch.load(path,map_location='cpu',weights_only=False)['model']
    shared={k[len('shared.'):]:v for k,v in saved.items() if k.startswith('shared.')}
    model.load_state_dict(shared,strict=True)
    model.fc.load_state_dict(fresh,strict=True)
    assert all(torch.equal(v.cpu(),shared[k]) for k,v in model.state_dict().items() if not k.startswith('fc.'))
    return dict(source=str(path),source_sha256=c.sha(path),strict_shared_transfer=True,
        both_energy_heads_discarded=True,task_head_sha256=c.digest_state(model.fc.state_dict()))
