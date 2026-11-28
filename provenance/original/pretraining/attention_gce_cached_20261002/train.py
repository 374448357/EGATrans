"""Fixed-budget training; shadow stopping decisions never alter the trajectory."""
import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
import common as c
from model import EnergyModel,backbone,transfer
from observer import ShadowStop
from benchmark_metrics import metrics
from train_augment_raw import train_one_epoch
from DataSet.augments import augmenters
from loss import MultiLossUncertainty
from legacy_regression_loss import GeneralizedCrossEntropyLossRegression
from losses import generalized_error, weighted_error_sum


def record(out,row):
    with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print('EPOCH',json.dumps(row),flush=True)


def gradients(model):
    values=[p.grad for p in model.parameters() if p.grad is not None]
    assert values and all(torch.isfinite(v).all() for v in values)
    norm=float(torch.sqrt(sum(v.square().sum() for v in values)))
    assert norm>0
    return norm


def finish(out,report):
    c.guard()
    c.write(out/'report.json',report)
    c.write(out/'result_manifest.json',{p.name:c.sha(p) for p in out.iterdir() if p.is_file()})
    (out/'DONE').touch()
    print('DONE',json.dumps(report),flush=True)
    return report


def validation_subset(frame, cfg):
    # Keep original microbatch boundaries: unmasked padding affects predictions.
    batch=cfg['microbatch']
    groups=list(range(0,len(frame),batch))
    rng=np.random.RandomState(cfg['validation_subset_seed'])
    count=min(len(groups),max(1,cfg['validation_subset_size']//batch))
    starts=sorted(rng.choice(groups,count,replace=False).tolist())
    indices=[i for start in starts for i in range(start,min(start+batch,len(frame)))]
    return frame.iloc[indices].copy()


def pretrain(mode,protocol,out,smoke=False):
    cfg=protocol['pretraining']
    assert cfg['q']==0.7 and cfg['archive_every']==10
    c.seed(cfg['seed'])
    model=EnergyModel(mode).cuda()
    features=c.Features()
    frames={s:pd.read_csv(c.ROOT/f'inputs/pretraining_{s}.csv',float_precision='round_trip') for s in ('train','validation')}
    c.write(out/'cache_preparation.json',features.prime(frames))
    evaluation_frames={'validation_subset':validation_subset(frames['validation'],cfg)}
    subset_path=out/'validation_subset.csv'
    evaluation_frames['validation_subset'].to_csv(subset_path,index=True,float_format='%.17g')
    c.write(out/'validation_subset_identity.json',dict(path=str(subset_path),sha256=c.sha(subset_path),
        original_indices=evaluation_frames['validation_subset'].index.tolist(),
        size=len(evaluation_frames['validation_subset']),original_size=len(frames['validation']),
        full_original_microbatches=True,seed=cfg['validation_subset_seed']))
    heads=['delta'] if mode=='single' else ['delta','E']
    epochs=1 if smoke else protocol['run_epochs']
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=c.scheduler(optimizer,cfg['epochs']*math.ceil(len(frames['train'])/cfg['effective_batch']),cfg['lr'],cfg['warmup'])
    c.write(out/'config.json',dict(protocol=protocol,mode=mode,smoke=smoke))
    model.eval()
    p,a=features.tensors(frames['train'].iloc[:4])
    output=model(p,a)
    checks={}
    for head in heads:
        own=model.shared.fc.weight if head=='delta' else model.energy_head.weight
        params=[own,model.shared.embedding_apta.weight,model.shared.embedding_protein.weight]
        if mode=='dual':params.append(model.energy_head.weight if head=='delta' else model.shared.fc.weight)
        y=torch.tensor(frames['train']['y_'+head].iloc[:4].to_numpy(),device='cuda')
        w=torch.tensor(frames['train']['weight'].iloc[:4].to_numpy(),device='cuda')
        g=torch.autograd.grad(weighted_error_sum(output[head],y,w,cfg['q'])/len(y),params,retain_graph=True,allow_unused=True)
        assert all(v is not None and torch.isfinite(v).all() and v.abs().sum()>0 for v in g[:3])
        if mode=='dual':assert g[-1] is None
        checks[head]=[None if v is None else float(v.norm()) for v in g]
    c.write(out/'head_gradient_checks.json',dict(status='PASS',heads=checks))
    del p,a,output,g,y
    c.seed(cfg['seed'])
    started=time.perf_counter()
    best=float('inf')
    best_epoch=0
    meta=dict(mode=mode,protocol=protocol,loss_definition=cfg['loss'],q=cfg['q'],seed=cfg['seed'])
    def save(path,epoch):
        c.save(path,model,optimizer,scheduler,epoch,meta)

    def evaluate(epoch,prefix):
        results={}
        model.eval()
        with torch.inference_mode():
            for split,frame in evaluation_frames.items():
                if smoke:frame=frame.head(8)
                scores={h:[] for h in heads}
                for start in range(0,len(frame),cfg['microbatch']):
                    p,a=features.tensors(frame.iloc[start:start+cfg['microbatch']])
                    pred=model(p,a)
                    for h in heads:scores[h].extend(pred[h].cpu().tolist())
                results[split]={h:c.measure(frame['y_'+h],scores[h]) for h in heads}
                for h in heads:
                    error=np.square(np.asarray(scores[h])-frame['y_'+h].to_numpy())
                    robust=np.expm1(cfg['q']*np.log1p(error))/cfg['q']
                    results[split][h]['weighted_generalized_error']=float(np.mean(frame.weight.to_numpy()*robust))
                    results[split][h]['weighted_MSE']=float(np.mean(frame.weight.to_numpy()*error))
                    results[split][h]['MAE']=float(np.sqrt(error).mean())
                table=frame.copy()
                for h in heads:table['prediction_'+h]=scores[h]
                table.to_csv(out/f'{prefix}_{split}_{epoch:04d}.csv',index=False,float_format='%.17g')
        return results

    for epoch in range(1,epochs+1):
        epoch_started=time.perf_counter()
        model.train()
        order=torch.randperm(len(frames['train'])).tolist()
        if smoke:order=order[:cfg['effective_batch']]
        total=count=0
        max_grad=0.
        head_totals={h:dict(weighted_generalized_error=0.,weighted_MSE=0.) for h in heads}
        for begin in range(0,len(order),cfg['effective_batch']):
            group=order[begin:begin+cfg['effective_batch']]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0,len(group),cfg['microbatch']):
                rows=frames['train'].iloc[group[offset:offset+cfg['microbatch']]]
                p,a=features.tensors(rows)
                pred=model(p,a)
                w=torch.tensor(rows.weight.to_numpy(),dtype=torch.float32,device='cuda')
                terms=[]
                for h in heads:
                    target=torch.tensor(rows['y_'+h].to_numpy(),dtype=torch.float32,device='cuda')
                    terms.append(weighted_error_sum(pred[h],target,w,cfg['q']))
                    error=(pred[h]-target).square()
                    head_totals[h]['weighted_generalized_error']+=float(terms[-1].detach())
                    head_totals[h]['weighted_MSE']+=float((w*error).sum().detach())
                    if epoch==1 and begin==0 and offset==0:
                        c.write(out/f'first_batch_loss_{h}.json',dict(
                            q=cfg['q'],head=h,effective_batch_rows=len(group),
                            row_indices=rows.index.tolist(),prediction=pred[h].detach().cpu().tolist(),
                            target=target.cpu().tolist(),weight=w.cpu().tolist(),
                            squared_error=error.detach().cpu().tolist(),
                            generalized_error=generalized_error(error,cfg['q']).detach().cpu().tolist(),
                            weighted_sum=float(terms[-1].detach())))
                loss=sum(terms)/len(heads)/len(group)
                assert torch.isfinite(loss)
                loss.backward()
                total+=float(loss.detach())*len(group)
                count+=len(rows)
            max_grad=max(max_grad,gradients(model))
            nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        row=dict(epoch=epoch,train_loss=total/count,head_objectives={h:{k:v/count for k,v in values.items()} for h,values in head_totals.items()},
            gradient_norm=max_grad,lr=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-started,
            training_seconds=time.perf_counter()-epoch_started,training_rows=count,
            optimizer_updates=math.ceil(count/cfg['effective_batch']),
            evaluation_seconds=0.,checkpoint_seconds=0.)
        if epoch%cfg['evaluate_every']==0 or epoch==epochs:
            evaluation_started=time.perf_counter()
            observed=evaluate(epoch,'evaluation')
            row['evaluation_seconds']=time.perf_counter()-evaluation_started
            score=float(np.mean([observed['validation_subset'][h]['RMSE']**2 for h in heads]))
            row['evaluation']=observed
            checkpoint_started=time.perf_counter()
            if score<best:
                best,best_epoch=score,epoch
                save(out/'selected_checkpoint.pt',epoch)
            save(out/'last.pt',epoch)
            row['checkpoint_seconds']+=time.perf_counter()-checkpoint_started
        if epoch%cfg['archive_every']==0 or epoch==epochs:
            checkpoint_started=time.perf_counter()
            save(out/f'epoch_{epoch:04d}.pt',epoch)
            row['checkpoint_seconds']+=time.perf_counter()-checkpoint_started
        row['epoch_wall_seconds']=time.perf_counter()-epoch_started
        row['protein_cache']=features.protein.cache_info()._asdict()
        row['rna_cache']=features.rna.cache_info()._asdict()
        record(out,row)
    model.load_state_dict(torch.load(out/'selected_checkpoint.pt',map_location='cpu',weights_only=False)['model'],strict=True)
    selected=evaluate(best_epoch,'selected')
    saved=torch.load(out/'selected_checkpoint.pt',map_location='cpu',weights_only=False)
    assert saved['q']==cfg['q'] and saved['seed']==cfg['seed'] and saved['loss_definition']==cfg['loss']
    p,a=features.tensors(frames['validation'].iloc[:4])
    model.eval()
    with torch.inference_mode():
        before={h:v.detach().clone() for h,v in model(p,a).items()}
        model.load_state_dict(saved['model'],strict=True)
        after=model(p,a)
        for h in heads:torch.testing.assert_close(before[h],after[h],rtol=0,atol=0)
    c.write(out/'roundtrip_check.json',dict(status='PASS',epoch=best_epoch,strict=True,identical_predictions=True))
    healthy=all(v['R2'] is not None and v['R2']>0 and v['prediction_std']>.05*v['target_std']
        for split in selected.values() for v in split.values())
    return finish(out,dict(status='PASS',status_meaning='Execution checks passed, not a convergence claim',
        stage='pretraining',mode=mode,smoke=smoke,seed=cfg['seed'],loss_definition=cfg['loss'],q=cfg['q'],
        last_epoch=epoch,selected_epoch=best_epoch,selected_metrics=selected,selected_meets_learning_criteria=healthy,
        evaluation_scope='Fixed internal validation subset only; not full validation or downstream performance',
        training_rows=len(frames['train']),scheduler_budget_epochs=cfg['epochs'],
        validation_subset_rows=len(evaluation_frames['validation_subset']),
        selected_checkpoint=str(out/'selected_checkpoint.pt'),checkpoint_sha256=c.sha(out/'selected_checkpoint.pt'),
        stop_reason='fixed_budget_no_early_termination',seconds=time.perf_counter()-started,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))


class InteractionData(Dataset):
    def __init__(self,frame,features):self.frame,self.features=frame.reset_index(drop=True),features
    def __len__(self):return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        return self.features.protein(row.embedding_key),row.Sequence,torch.tensor([ord(x.upper())-64 for x in row.Protein_seq]),float(row.y)


def collate(batch):
    p,a,codes,y=zip(*batch)
    return pad_sequence(p,batch_first=True),a,pad_sequence(codes,batch_first=True),torch.tensor(y)


def downstream(task,arm,protocol,out,smoke=False,parent=None):
    cfg=protocol[task]
    c.seed(cfg['seed'])
    model=backbone().cuda()
    initialized=dict(fresh_model_sha256=c.digest_state(model.state_dict()))
    if arm!='scratch':
        if parent is None:
            ledger=[json.loads(s) for s in (c.ROOT/'submissions.jsonl').read_text().splitlines()]
            entry,=[r for r in ledger if r['stage']=='pretrain' and r['arm']==arm]
            parent=c.ROOT/'results'/('pretrain_'+arm)/entry['job']
        assert (parent/'DONE').exists()
        report=json.loads((parent/'report.json').read_text())
        path=Path(report['selected_checkpoint'])
        assert c.sha(path)==report['checkpoint_sha256']
        initialized['transfer']=transfer(model,path)
        initialized['pretraining_effective']=report['selected_meets_learning_criteria']
    initialized['initialized_model_sha256']=c.digest_state(model.state_dict())
    c.write(out/'initialization.json',initialized)
    c.write(out/'config.json',dict(task=task,arm=arm,protocol=protocol,smoke=smoke))
    frames={s:pd.read_csv(c.ROOT/f'inputs/{task}_{s}_1.csv',float_precision='round_trip') for s in ('train','test')}
    smoke_reference=pd.concat([frames['train'][frames['train'].y==label].head(4) for label in (0,1)]) if task=='classification' else frames['train'].head(8)
    features=c.Features()
    epochs=2 if smoke else cfg['epochs']
    lr=protocol['downstream_lr']
    if task=='classification':
        frame=frames['train']
        if smoke:frame=frame.iloc[np.argsort(-frame.Protein_seq.str.len().to_numpy())[:32]]
        counts=frame.y.value_counts().to_dict()
        sampler=WeightedRandomSampler(torch.tensor([1/counts[y] for y in frame.y],dtype=torch.double),len(frame),replacement=True)
        loader=DataLoader(InteractionData(frame,features),batch_size=cfg['batch_size'],sampler=sampler,collate_fn=collate,num_workers=0)
        optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=cfg['weight_decay'])
        scheduler=c.scheduler(optimizer,cfg['epochs']*math.ceil(len(frames['train'])/cfg['batch_size']),lr,cfg['warmup'])
        augs=augmenters(entropy_mode='probabilistic',num_mutations=3)
        balancer=MultiLossUncertainty(num_losses=5).cuda().requires_grad_(False)
    else:
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg['weight_decay'])
        scheduler=c.scheduler(optimizer,cfg['epochs']*math.ceil(len(frames['train'])/cfg['effective_batch']),lr,cfg['warmup'])
        mu,sigma=float(frames['train'].y.mean()),float(frames['train'].y.std(ddof=0))
        assert sigma>0
        c.write(out/'target_transform.json',dict(mean=mu,std=sigma,fit='training only'))
        def mix_mse(pred,ya,yb,lam):return lam*(pred-ya).square().mean()+(1-lam)*(pred-yb).square().mean()
        generalized=GeneralizedCrossEntropyLossRegression(loss_fn=mix_mse)
    c.seed(cfg['seed'])
    rules={'test_selected':ShadowStop('max' if task=='classification' else 'min',min_delta=0.),
           'train_loss':ShadowStop('min',min_delta=protocol['observers']['loss_min_delta'])}
    global_best={k:None for k in rules}
    started=time.perf_counter()

    def evaluate(frame):
        # Smoke uses train-only samples, never the outer-test set.
        model.eval()
        raw=[]
        with torch.inference_mode():
            for start in range(0,len(frame),cfg['evaluation_batch']):
                p,a=features.tensors(frame.iloc[start:start+cfg['evaluation_batch']])
                pred,_,_=model(a,p)
                raw.extend(pred.flatten().cpu().tolist())
        raw=np.asarray(raw)
        y=frame.y.to_numpy()
        if task=='classification':
            score=torch.sigmoid(torch.tensor(raw)).numpy()
            clean_loss=float(np.mean(np.logaddexp(0,raw)-y*raw))
        else:
            score=raw*sigma+mu
            clean_loss=float(np.mean((score-y)**2))
        return dict(loss=clean_loss,metrics=metrics(task,y,score),prediction_std=float(score.std())),score

    for epoch in range(1,epochs+1):
        if task=='classification':
            objective=train_one_epoch(SimpleNamespace(loss='BCE'),model,loader,optimizer,nn.BCEWithLogitsLoss(),
                scheduler,augs,torch.device('cuda'),balancer)
            grad=gradients(model)
        else:
            model.train()
            order=torch.randperm(len(frames['train'])).tolist()
            if smoke:order=order[:cfg['effective_batch']]
            total=count=0
            grad=0.
            for begin in range(0,len(order),cfg['effective_batch']):
                group=order[begin:begin+cfg['effective_batch']]
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0,len(group),cfg['microbatch']):
                    rows=frames['train'].iloc[group[offset:offset+cfg['microbatch']]]
                    p,a=features.tensors(rows)
                    y=torch.tensor((rows.y.to_numpy()-mu)/sigma,dtype=torch.float32,device='cuda')
                    lam=float(np.random.beta(cfg['mixup_alpha'],cfg['mixup_alpha']))
                    index=torch.randperm(len(rows),device='cuda')
                    pred,_,_=model(lam*a+(1-lam)*a[index],lam*p+(1-lam)*p[index])
                    value=generalized(pred.flatten(),y,y[index],lam)
                    loss=value*len(rows)/len(group)
                    assert torch.isfinite(loss)
                    loss.backward()
                    total+=float(value.detach())*len(rows)
                    count+=len(rows)
                grad=max(grad,gradients(model))
                nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            objective=total/count
        assert np.isfinite(objective) and all(torch.isfinite(p).all() for p in model.parameters())
        train_eval,_=evaluate(smoke_reference if smoke else frames['train'])
        test_eval,_=evaluate(smoke_reference if smoke else frames['test'])
        values={'test_selected':test_eval['metrics']['AUC'] if task=='classification' else test_eval['metrics']['RMSE'],
                'train_loss':train_eval['loss']}
        triggered=[]
        for name,rule in rules.items():
            event=rule.update(epoch,values[name])
            if event['improved']:
                c.save(out/f'{name}_shadow_best.pt',model,optimizer,scheduler,epoch,
                    dict(rule=rule.state(),criterion=name,task=task,arm=arm))
            if event['triggered']:
                shutil.copy2(out/f'{name}_shadow_best.pt',out/f'{name}_at_stop_best.pt')
                c.save(out/f'{name}_trigger_epoch.pt',model,optimizer,scheduler,epoch,dict(rule=rule.state(),task=task,arm=arm))
                c.write(out/f'{name}_first_trigger.json',dict(rule=rule.state(),training_continues=True))
                triggered.append(name)
            value=values[name]
            improves=value is not None and (global_best[name] is None or
                (value>global_best[name]['value'] if rule.mode=='max' else value<global_best[name]['value']))
            if improves:
                global_best[name]=dict(epoch=epoch,value=value)
                c.save(out/f'{name}_all_epoch_best.pt',model,optimizer,scheduler,epoch,dict(task=task,arm=arm))
        row=dict(epoch=epoch,training_objective=float(objective),gradient_norm=grad,lr=optimizer.param_groups[0]['lr'],
            clean_train=train_eval,test_diagnostic=test_eval,smoke_train_only=smoke,
            observers={k:v.state() for k,v in rules.items()},triggered=triggered,seconds=time.perf_counter()-started)
        record(out,row)
        if epoch%10==0 or epoch==epochs:
            c.save(out/'last.pt',model,optimizer,scheduler,epoch,dict(task=task,arm=arm,protocol=protocol))
    assert epoch==epochs
    exports={}
    choices={'final':out/'last.pt'}
    for name,rule in rules.items():
        choices[name+'_shadow']=out/(f'{name}_at_stop_best.pt' if rule.trigger_epoch is not None else f'{name}_shadow_best.pt')
        choices[name+'_all_epoch']=out/f'{name}_all_epoch_best.pt'
        if rule.trigger_epoch is not None:choices[name+'_trigger_current']=out/f'{name}_trigger_epoch.pt'
    for name,path in choices.items():
        state=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'],strict=True)
        frame=smoke_reference if smoke else frames['test']
        result,scores=evaluate(frame)
        output=frame.copy()
        output['prediction']=scores
        if task=='classification':output['predicted_label']=(scores>=.5).astype(int)
        target=out/f'{name}_predictions.csv'
        output.to_csv(target,index=False,float_format='%.17g')
        exports[name]=dict(epoch=int(state['epoch']),metrics=result['metrics'],checkpoint=str(path),
            checkpoint_sha256=c.sha(path),predictions_sha256=c.sha(target),
            test_selected_bias=name.startswith('test_selected'))
    return finish(out,dict(status='PASS',task=task,arm=arm,fold=1,smoke=smoke,epochs_completed=epoch,
        training_never_stopped=True,observers={k:v.state() for k,v in rules.items()},
        global_best=global_best,exports=exports,outer_test_evaluated=not smoke,
        limitation='Test-selected rule is biased diagnostic; train-loss is not independent validation; fold1 only.',
        seconds=time.perf_counter()-started,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pretrain','classification','regression'])
    parser.add_argument('arm',nargs='?',choices=['single','dual','scratch'])
    args=parser.parse_args()
    c.guard()
    protocol=json.loads((c.ROOT/'protocol.json').read_text())
    if args.stage=='smoke':
        parents={}
        for mode in ('single','dual'):
            out=c.output('smoke_pretrain_'+mode)
            pretrain(mode,protocol,out,True)
            parents[mode]=out
            gc.collect();torch.cuda.empty_cache()
        for task in ('classification','regression'):
            for arm in ('scratch','single','dual'):
                downstream(task,arm,protocol,c.output('smoke_'+task+'_'+arm),True,parents.get(arm))
                gc.collect();torch.cuda.empty_cache()
    elif args.stage=='pretrain':
        assert args.arm in ('single','dual')
        pretrain(args.arm,protocol,c.output('pretrain_'+args.arm))
    else:
        assert args.arm is not None
        downstream(args.stage,args.arm,protocol,c.output(args.stage+'_'+args.arm))


if __name__=='__main__':main()
