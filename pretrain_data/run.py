"""Fixed seed15 lr1e-5 20-epoch recipe. Pretraining tables are deliberately NOT distributed."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pretrain_data.utils import MODULE_ROOT as ROOT, read, verify_assets
from pretrain_data.data import Features

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True,help='User-provided pretraining_train.csv and pretraining_validation.csv')
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();cfg=read(ROOT/'config.json');verify_assets()
    print('Required unreleased tables: train 270681 rows; validation 67100 rows.')
    print('Seed15, peak1e-5, original300-epoch scheduler/30-epoch warmup, stop20, save every epoch.')
    print('No rows, target normalizers, or labels are synthesized by this program.')
    if a.dry_run:return
    import pandas as pd
    import torch
    from pretrain_data import utils as c
    from pretrain_data import engine
    from pretrain_data.resident import PreparedInputs
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert torch.cuda.mem_get_info()[0]>=20*2**30
    frames={s:pd.read_csv(a.inputs/f'pretraining_{s}.csv',float_precision='round_trip') for s in ['train','validation']}
    for f in frames.values():
        assert {'Sequence','embedding_key','y_delta','y_E','weight'}<=set(f.columns)
        assert f[['y_delta','y_E','weight']].notna().all().all()
        assert (f.weight>=0).all()
    assert len(frames['train'])==270681 and len(frames['validation'])==67100
    a.output.mkdir(parents=True,exist_ok=False);c.guard=verify_assets
    torch.set_num_threads(4)
    features=Features(a.features,'cuda')
    inputs=PreparedInputs(pd.concat(list(frames.values()),ignore_index=True),features)
    model,_,_=engine.setup(cfg['pretraining'],len(frames['train']))
    initial=c.digest_state(model.state_dict());del model
    c.write(a.output/'release_execution.json',dict(source_functions='setup/train/evaluate copied verbatim',
        initial_hash=initial,limitation='Relocated recipe, not a claim that this new execution matches the historical GPU run'))
    engine.train(cfg,frames,features,inputs,a.output,dict(initial_hash=initial))

if __name__=='__main__':main()
