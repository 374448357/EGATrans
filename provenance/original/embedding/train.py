"""Fold-specific robust pretraining followed by two independent fine-tunes."""
import argparse
from functools import lru_cache
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler

import common as c

parser=argparse.ArgumentParser()
parser.add_argument('task',choices=['pretraining','classification','regression'])
parser.add_argument('--fold',type=int,choices=range(1,6),required=True)
parser.add_argument('--smoke',action='store_true')
args=parser.parse_args()
c.guard()
assert torch.cuda.is_available() and torch.cuda.device_count()==1
protocol=json.loads((c.ROOT/'protocol.json').read_text())
config=protocol[args.task]
seed=protocol['seed']
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
out=c.output('smoke' if args.smoke else 'train',args.task,args.fold)
sys.path.insert(0,str(c.ROOT/'source/egatrans'))
from Network.image_seq_Affinity import transform_seq_linear
from utils import init_weights,mixup_data_seq,mixup_criterion,compute_l2_loss
from loss_myself import GeneralizedCrossEntropyLossRegression

feature_dir=c.ROOT/'features'
assert (feature_dir/'DONE').exists()
feature_report=json.loads((feature_dir/'report.json').read_text())
assert c.sha(feature_dir/'manifest.json')==feature_report['embedding_manifest_sha256']
embeddings=json.loads((feature_dir/'manifest.json').read_text())
verified=set()
alphabet=dict(A=1,T=2,C=3,G=4,U=5)


@lru_cache(maxsize=32)
def embedding(key):
    record=embeddings[key]
    if key not in verified:
        assert c.sha(record['path'])==record['sha256']
        verified.add(key)
    saved=torch.load(record['path'],map_location='cpu')
    assert saved['layer']==33 and c.key(saved['sequence'])==key
    return saved['representation'].float()


class Samples(Dataset):
    def __init__(self,frame):
        self.frame=frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self,i):
        row=self.frame.iloc[i]
        a=torch.tensor([alphabet.get(x.upper(),0) for x in row.Sequence])
        return embedding(row.embedding_key),a,float(row.y),float(row.get('weight',1.))


def collate(batch):
    protein,apta,y,w=zip(*batch)
    return (pad_sequence(protein,batch_first=True),pad_sequence(apta,batch_first=True),
            torch.tensor(y,dtype=torch.float32),torch.tensor(w,dtype=torch.float32))


def loader(frame,training=False,task=None):
    # Original model squeezes singleton batches; merge the final singleton.
    if training and task=='classification':
        labels=frame.y.to_numpy()
        weights=np.where(labels==1,(len(labels)-labels.sum())/labels.sum(),1.)
        sampler=WeightedRandomSampler(torch.tensor(weights,dtype=torch.double),len(weights),
            replacement=True,generator=torch.Generator().manual_seed(seed))
    else:
        sampler=torch.utils.data.RandomSampler(Samples(frame)) if training else torch.utils.data.SequentialSampler(Samples(frame))
    class Batches:
        def __iter__(self):
            ids=list(iter(sampler))
            batches=[ids[i:i+32] for i in range(0,len(ids),32)]
            if len(batches)>1 and len(batches[-1])==1:
                batches[-2].extend(batches.pop())
            yield from batches
        def __len__(self):
            n=(len(frame)+31)//32
            return n-1 if len(frame)%32==1 and n>1 else n
    return DataLoader(Samples(frame),batch_sampler=Batches(),collate_fn=collate,num_workers=0)


def new_model():
    m=transform_seq_linear()
    init_weights(m)
    assert sum(p.numel() for p in m.parameters())==579824
    return m.cuda()


def save(model,optimizer,scheduler,epoch):
    path=out/('epoch_%04d.pt'%epoch)
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        epoch=epoch,seed=seed,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        numpy_rng=np.random.get_state(),python_rng=random.getstate()),path)
    link=out/'last_checkpoint.pt'
    if link.is_symlink():
        link.unlink()
    else:
        assert not link.exists()
    link.symlink_to(path.name)
    return path


def step(model,batch,optimizer,task):
    protein,apta,y,w=[x.cuda() for x in batch]
    apta=nn.functional.one_hot(apta.long(),num_classes=6).float()
    optimizer.zero_grad(set_to_none=True)
    if task=='regression':
        p,a,ya,yb,lam=mixup_data_seq(protein,apta,y)
        score,_=model(p,a)
        loss=GeneralizedCrossEntropyLossRegression(loss_fn=mixup_criterion)(score.flatten(),ya,yb,lam)
    else:
        score,_=model(protein,apta)
        if task=='classification':
            loss=nn.functional.binary_cross_entropy_with_logits(score.flatten(),y)
        else:
            e=(score.flatten()-y).square()
            loss=(w*c.robust_error(e,protocol['pretraining']['q'])).mean()
    if task!='classification':
        loss=loss+compute_l2_loss(model,protocol[task]['l2'])
    assert torch.isfinite(loss)
    loss.backward()
    if args.smoke:
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
    optimizer.step()
    return float(loss.detach()),len(y)


def infer(model,data_loader,task):
    model.eval()
    scores,features=[],[]
    with torch.inference_mode():
        for protein,apta,_,_ in data_loader:
            score,representation=model(protein.cuda(),nn.functional.one_hot(apta.long(),num_classes=6).float().cuda())
            if task=='classification':
                score=score.sigmoid()
            assert torch.isfinite(score).all() and torch.isfinite(representation).all()
            scores.extend(score.flatten().cpu().tolist())
            features.append(representation.cpu().numpy())
    return np.asarray(scores),np.concatenate(features)


started=time.perf_counter()
model=new_model()
initialization=dict(historical_checkpoint_loaded=False)
pre_checkpoint=None
if args.task=='pretraining':
    train=pd.read_csv(c.ROOT/'inputs'/('pretraining_%s.csv'%args.fold),float_precision='round_trip')
else:
    train=pd.read_csv(c.ROOT/'inputs'/('%s_train_%s.csv'%(args.task,args.fold)),float_precision='round_trip')
    jobs=json.loads((c.ROOT/'submissions.json').read_text())
    pre=next(j for j in jobs if j['task']=='pretraining' and j['stage']=='train' and j['fold']==args.fold)
    directory=c.ROOT/'results/train/pretraining'/('fold_%s'%args.fold)/pre['job_id']
    assert (directory/'DONE').exists()
    pre_report=json.loads((directory/'report.json').read_text())
    pre_checkpoint=directory/'last_checkpoint.pt'
    assert c.sha(pre_checkpoint)==pre_report['checkpoint_sha256']
    state=torch.load(pre_checkpoint,map_location='cpu')['model']
    model.load_state_dict(state,strict=True)
    assert all(torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items())
    initialization.update(checkpoint=str(pre_checkpoint),sha256=c.sha(pre_checkpoint),strict=True,
        head_reset=args.task=='classification')
    if args.task=='classification':
        init_weights(model.classifier[-1])
    del state
c.write(out/'initialization.json',initialization)
c.write(out/'config.json',dict(task=args.task,fold=args.fold,seed=seed,smoke=args.smoke,config=config,
    model=protocol['model'],params=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name(),
    memory_free_GiB=torch.cuda.mem_get_info()[0]/2**30,torch_version=torch.__version__,train_rows=len(train),
    selection=protocol['selection'],features_sha256=c.sha(feature_dir/'manifest.json')))
train_loader=loader(train,True,args.task)
optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'])
if args.task=='classification':
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.3,patience=3)
else:
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=config['eta_min'])

if args.smoke:
    assert args.task=='pretraining'
    loss,_=step(model,next(iter(train_loader)),optimizer,'pretraining')
    checkpoint=save(model,optimizer,scheduler,0)
    before,_=infer(model,loader(train.iloc[:2]),'pretraining')
    fresh=new_model()
    fresh.load_state_dict(torch.load(checkpoint,map_location='cpu')['model'],strict=True)
    after,_=infer(fresh,loader(train.iloc[:2]),'pretraining')
    np.testing.assert_array_equal(before,after)
    smoke_losses={'pretraining':loss}
    for task in ['classification','regression']:
        fresh.load_state_dict(torch.load(checkpoint,map_location='cpu')['model'],strict=True)
        if task=='classification':
            init_weights(fresh.classifier[-1])
        fresh.train()
        data=pd.read_csv(c.ROOT/'inputs'/('%s_train_%s.csv'%(task,args.fold)))
        opt=torch.optim.Adam(fresh.parameters(),lr=protocol[task]['lr'])
        smoke_losses[task],_=step(fresh,next(iter(loader(data,True,task))),opt,task)
    c.finish(out,dict(status='PASS',losses=smoke_losses,strict_roundtrip=True,test_metrics_computed=False,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.perf_counter()-started))
    sys.exit(0)

for epoch in range(1,config['epochs']+1):
    model.train()
    total,count=0.,0
    for batch in train_loader:
        loss,n=step(model,batch,optimizer,args.task)
        total+=loss*n
        count+=n
    assert count==len(train)
    scheduler.step(total/count) if args.task=='classification' else scheduler.step()
    row=dict(epoch=epoch,train_loss=total/count,lr=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-started)
    with (out/'history.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')
    print('EPOCH',json.dumps(row),flush=True)
    if epoch%25==0 or epoch==config['epochs']:
        save(model,optimizer,scheduler,epoch)
torch.cuda.synchronize()
training_seconds=time.perf_counter()-started
checkpoint=out/'last_checkpoint.pt'
saved=torch.load(checkpoint,map_location='cpu')
assert saved['epoch']==config['epochs']
model.load_state_dict(saved['model'],strict=True)
del saved
report=dict(status='PASS',task=args.task,fold=args.fold,seed=seed,selection='fixed_final_epoch',
    final_epoch=config['epochs'],training_seconds=training_seconds,checkpoint_sha256=c.sha(checkpoint),
    peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,test_metrics_computed=False)
if args.task!='pretraining':
    test=pd.read_csv(c.ROOT/'inputs'/('%s_test_%s.csv'%(args.task,args.fold)),float_precision='round_trip')
    assert set(train.pair_key).isdisjoint(test.pair_key)
    test_loader=loader(test)
    start=time.perf_counter()
    scores,features=infer(model,test_loader,args.task)
    torch.cuda.synchronize()
    report['inference_seconds']=time.perf_counter()-start
    measured=c.metrics(args.task,test.y,scores)
    prediction=test.copy()
    prediction['prediction']=scores
    if args.task=='classification':
        prediction['predicted_label']=(scores>=.5).astype(int)
    prediction.to_csv(out/'predictions.csv',index=False,float_format='%.17g')
    c.write(out/'metrics.json',measured)
    pretrained=new_model()
    pretrained.load_state_dict(torch.load(pre_checkpoint,map_location='cpu')['model'],strict=True)
    _,before_features=infer(pretrained,test_loader,args.task)
    np.savez_compressed(out/'pair_representations.npz',original_row_index=test.original_row_index.to_numpy(),
        pretrained=before_features,finetuned=features)
    assert c.sha(pre_checkpoint)==initialization['sha256'], 'Input pretraining checkpoint modified'
    report.update(metrics=measured,test_rows=len(test),test_metrics_computed=True,
        predictions_sha256=c.sha(out/'predictions.csv'),representation_width=features.shape[1],
        input_checkpoint_unchanged=True)
c.finish(out,report)
