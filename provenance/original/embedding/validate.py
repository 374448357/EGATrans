"""CPU-only pre-submission syntax, data, loss, metric and state checks."""
import ast
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score,matthews_corrcoef,roc_auc_score

import common as c

c.guard()
for path in c.ROOT.glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
for path in c.ROOT.glob('*.sbatch'):
    subprocess.check_call(['bash','-n',str(path)])
sys.path.insert(0,str(c.ROOT/'source/egatrans'))
from Network.image_seq_Affinity import transform_seq_linear
model=transform_seq_linear()
copy=transform_seq_linear()
copy.load_state_dict(model.state_dict(),strict=True)
assert sum(p.numel() for p in model.parameters())==579824
error=torch.tensor([0.,.5,2.,10.],dtype=torch.float64,requires_grad=True)
value=c.robust_error(error,.7)
torch.testing.assert_close(value,((1+error)**.7-1)/.7)
assert value[0]==0 and torch.all(value[1:]>value[:-1])
value.sum().backward()
assert torch.isfinite(error.grad).all() and (error.grad>0).all()
torch.testing.assert_close(c.robust_error(error,0),torch.log1p(error))
assert not torch.isclose(value.mean(),c.robust_error(error.mean(),.7))
y=np.array([0,0,1,1,0,1])
p=np.array([.2,.7,.4,.8,.1,.9])
weights=np.array([1,2,3,1,1,2])
metric=c.metrics('classification',y,p,weights)
idx=np.repeat(np.arange(len(y)),weights)
ref=dict(AUC=roc_auc_score(y[idx],p[idx]),ACC=accuracy_score(y[idx],p[idx]>=.5),
    F1=f1_score(y[idx],p[idx]>=.5),MCC=matthews_corrcoef(y[idx],p[idx]>=.5))
for k in ref:
    assert abs(ref[k]-metric[k])<1e-12
reg=c.metrics('regression',y,p,weights)
repeat=c.metrics('regression',y[idx],p[idx])
for k in reg:
    assert abs(reg[k]-repeat[k])<1e-12
folds=[]
for fold in range(1,6):
    testframes=[]
    for task in ['classification','regression']:
        tr=pd.read_csv(c.ROOT/'inputs'/('%s_train_%s.csv'%(task,fold)))
        te=pd.read_csv(c.ROOT/'inputs'/('%s_test_%s.csv'%(task,fold)))
        assert set(tr.pair_key).isdisjoint(te.pair_key)
        assert set(tr.original_row_index).isdisjoint(te.original_row_index)
        testframes.append(te)
    tests=pd.concat(testframes)
    pseudo=pd.read_csv(c.ROOT/'inputs'/('pretraining_%s.csv'%fold))
    excluded=pd.read_csv(c.ROOT/'inputs'/('pretraining_excluded_%s.csv'%fold))
    assert set(pseudo.parent_key).isdisjoint(excluded.parent_key)
    assert not pseudo.protein_key.isin(set(tests.protein_key)).any()
    assert not pseudo.aptamer_key.isin(set(tests.aptamer_key)|set(tests.aptamer_key.str[::-1])).any()
    assert set(pseudo.weight)=={.25,.4}
    np.testing.assert_allclose(pseudo.y,np.log10(pseudo.inplaced_energy),atol=1e-12)
    folds.append(dict(fold=fold,pretraining_rows=len(pseudo),parents=pseudo.parent_key.nunique()))
c.write(c.ROOT/'pre_submit_checks.json',dict(status='PASS',folds=folds,
    checks=['Python syntax','shell syntax','model construction and strict state reload',
        'generalized regression formula and finite gradients','weighted metrics vs explicit resampling',
        'joint test protein/aptamer/reverse/parent exclusion','nonconstant ipTM weighting'],
    gpu_forward_test='separate dependency-gating smoke job, not yet run',
    pretrained_weight_unchanged='historical checkpoint never opened by these runners'))
print('PRE_SUBMIT_PASS',json.dumps(folds),flush=True)
