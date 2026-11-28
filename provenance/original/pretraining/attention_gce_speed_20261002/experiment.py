"""One GPU, sequential correctness/profiling/one-epoch phases; unchanged model."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'attention_gce_cached_20261002'
sys.path.insert(0,str(SOURCE))
import numpy as np
import pandas as pd
import torch
import common as c
from model import EnergyModel
from losses import weighted_error_sum
from runner import exclusive_gpu
from train import validation_subset
from verify_speed import update as reference_update
from runtime import PreparedInputs,step


def guard():
    c.guard()
    for path,digest in json.loads((ROOT/'manifest.json').read_text()).items():
        assert c.sha(path)==digest,path


def setup(cfg,n):
    c.seed(cfg['seed'])
    model=EnergyModel('dual').cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=c.scheduler(optimizer,cfg['epochs']*math.ceil(n/cfg['effective_batch']),cfg['lr'],cfg['warmup'])
    c.seed(cfg['seed'])
    return model,optimizer,scheduler


def advance(arm,model,opt,scheduler,features,frame,inputs,group,cfg):
    if arm=='cached_cpu':
        return reference_update(model,features,frame,group,opt,scheduler,cfg)
    return step(model,inputs,group,opt,scheduler,cfg,weighted_error_sum,fast_checks=arm=='resident_fast')


def verify(cfg,frame,features,inputs,out):
    torch.use_deterministic_algorithms(True)
    c.seed(cfg['seed'])
    order=torch.randperm(len(frame)).tolist()
    groups=[order[:32],order[32:64],order[-25:]]
    for group in groups:
        for offset in range(0,len(group),4):
            ids=group[offset:offset+4]
            old=features.tensors(frame.iloc[ids])
            p,a,y,w=inputs.batch(ids)
            for x,z in zip(old,(p,a)):torch.testing.assert_close(x,z,rtol=0,atol=0)
            torch.testing.assert_close(y,torch.tensor(frame.iloc[ids][['y_delta','y_E']].to_numpy(),device='cuda',dtype=torch.float32),rtol=0,atol=0)
            torch.testing.assert_close(w,torch.tensor(frame.iloc[ids].weight.to_numpy(),device='cuda',dtype=torch.float32),rtol=0,atol=0)
    models=[];traces=[];initial=[]
    for arm in ['cached_cpu','resident','resident_fast']:
        model,opt,scheduler=setup(cfg,len(frame))
        initial.append(c.digest_state(model.state_dict()))
        values=[]
        for group in groups:
            result=advance(arm,model,opt,scheduler,features,frame,inputs,group,cfg)
            if arm=='cached_cpu':values.append(result)
            else:values.append((float(result[0][0])/len(group),float(result[1])))
        models.append((model,opt,scheduler));traces.append(values)
    assert len(set(initial))==1
    differences={}
    for i,arm in [(1,'resident'),(2,'resident_fast')]:
        torch.testing.assert_close(torch.tensor(traces[0],dtype=torch.float64),torch.tensor(traces[i],dtype=torch.float64),rtol=1e-5,atol=1e-6)
        d={}
        for category,pairs in [
            ('parameters',zip(models[0][0].state_dict().values(),models[i][0].state_dict().values())),
            ('gradients',((a.grad,b.grad) for a,b in zip(models[0][0].parameters(),models[i][0].parameters()) if a.grad is not None)),
            ('optimizer',((a[k],b[k]) for a,b in zip(models[0][1].state.values(),models[i][1].state.values()) for k in a))]:
            maximum=0.
            for a,b in pairs:
                torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
                maximum=max(maximum,float((a-b).abs().max()))
            d[category]=maximum
        differences[arm]=d
    class NonfiniteInput:
        def batch(self,ids):
            p,a,y,w=inputs.batch(ids)
            y=y.clone();y[0,0]=float('nan')
            return p,a,y,w
    probe,opt,scheduler=setup(cfg,len(frame));before=c.digest_state(probe.state_dict())
    rejected=False
    try:
        step(probe,NonfiniteInput(),groups[0],opt,scheduler,cfg,weighted_error_sum,fast_checks=True)
    except (AssertionError,RuntimeError):
        rejected=True
    assert rejected and c.digest_state(probe.state_dict())==before
    c.write(out/'equivalence.json',dict(status='PASS',initial_hash=initial[0],inputs_exact=True,
        deterministic=True,rtol=1e-5,atol=1e-6,group_sizes=[32,32,25],traces=traces,
        maximum_absolute_difference=differences,nonfinite_aborts_before_update=True,model_source_sha256=c.sha(SOURCE/'model.py'),
        native_attention_sha256=c.sha(SOURCE/'native_attention.py'),manifest_sha256=c.sha(ROOT/'manifest.json')))
    print('EQUIVALENCE_PASS',differences,flush=True)


def benchmark(cfg,frame,features,inputs,out):
    assert not torch.are_deterministic_algorithms_enabled()
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    c.seed(cfg['seed']);order=torch.randperm(len(frame)).tolist()
    times=[]
    arms=['cached_cpu','resident','resident_fast']
    for repeat,order_arms in enumerate([arms,list(reversed(arms))]):
        for arm in order_arms:
            model,opt,scheduler=setup(cfg,len(frame))
            for i in range(3):advance(arm,model,opt,scheduler,features,frame,inputs,order[i*32:(i+1)*32],cfg)
            torch.cuda.synchronize();started=time.perf_counter()
            for i in range(3,131):advance(arm,model,opt,scheduler,features,frame,inputs,order[i*32:(i+1)*32],cfg)
            torch.cuda.synchronize();elapsed=time.perf_counter()-started
            row=dict(arm=arm,repeat=repeat,updates=128,rows=4096,seconds=elapsed,rows_per_second=4096/elapsed)
            times.append(row);print('BENCHMARK',row,flush=True)
            del model,opt,scheduler;gc.collect();torch.cuda.empty_cache()
    medians={arm:statistics.median(r['seconds'] for r in times if r['arm']==arm) for arm in arms}
    profiles={}
    for arm in ['cached_cpu','resident_fast']:
        model,opt,scheduler=setup(cfg,len(frame))
        advance(arm,model,opt,scheduler,features,frame,inputs,order[:32],cfg)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for i in range(1,5):advance(arm,model,opt,scheduler,features,frame,inputs,order[i*32:(i+1)*32],cfg)
            torch.cuda.synchronize()
        profiles[arm]=[dict(name=k.key,count=k.count,self_cpu_us=k.self_cpu_time_total,
            self_cuda_us=getattr(k,'self_cuda_time_total',0)) for k in prof.key_averages()]
        del model,opt,scheduler;gc.collect();torch.cuda.empty_cache()
    c.write(out/'profile.json',profiles)
    c.write(out/'benchmark.json',dict(status='PASS',rows=times,median_seconds=medians,
        speed_ratio=medians['cached_cpu']/medians['resident_fast'],
        both_orders_tested=True,deterministic_algorithms=False,
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        caution='Short same-GPU benchmark, not a completed epoch or model-quality result'))


def pilot(protocol,frames,features,inputs,out):
    cfg=protocol['pretraining'];n=len(frames['train'])
    model,opt,scheduler=setup(cfg,n)
    initial=c.digest_state(model.state_dict())
    order=torch.randperm(n).tolist()
    totals=torch.zeros(5,dtype=torch.float64,device='cuda');max_grad=torch.zeros((),device='cuda')
    torch.cuda.synchronize();started=time.perf_counter()
    for begin in range(0,n,32):
        group=order[begin:begin+32]
        values,norm=step(model,inputs,group,opt,scheduler,cfg,weighted_error_sum,fast_checks=True)
        totals+=values;max_grad=torch.maximum(max_grad,norm)
        if (begin//32+1)%1000==0:
            torch.cuda.synchronize()
            print('PROGRESS',dict(epoch=1,updates=begin//32+1,rows=min(begin+32,n),seconds=time.perf_counter()-started),flush=True)
    torch.cuda.synchronize();train_seconds=time.perf_counter()-started
    values=(totals/n).cpu().tolist()
    checkpoint_started=time.perf_counter()
    checkpoint=out/'epoch_0001.pt'
    c.save(checkpoint,model,opt,scheduler,1,dict(protocol=protocol,seed=cfg['seed'],mode='dual',
        q=cfg['q'],loss_definition=cfg['loss'],initial_model_sha256=initial))
    checkpoint_seconds=time.perf_counter()-checkpoint_started
    subset=validation_subset(frames['validation'],cfg)
    scores={h:[] for h in ['delta','E']}
    model.eval();start=time.perf_counter()
    with torch.inference_mode():
        for begin in range(0,len(subset),4):
            ids=(n+subset.index[begin:begin+4].to_numpy()).tolist()
            p,a,_,_=inputs.batch(ids);pred=model(p,a)
            for h in scores:scores[h].extend(pred[h].cpu().tolist())
    evaluation_seconds=time.perf_counter()-start
    evaluation={h:c.measure(subset['y_'+h],scores[h]) for h in scores}
    table=subset.copy()
    for h in scores:table['prediction_'+h]=scores[h]
    table.to_csv(out/'validation_subset_epoch0001.csv',index=True,float_format='%.17g')
    row=dict(epoch=1,training_rows=n,train_loss=values[0],
        head_objectives=dict(delta=dict(weighted_generalized_error=values[1],weighted_MSE=values[2]),
                             E=dict(weighted_generalized_error=values[3],weighted_MSE=values[4])),
        gradient_norm=float(max_grad),lr=opt.param_groups[0]['lr'],training_seconds=train_seconds,
        checkpoint_seconds=checkpoint_seconds,evaluation_seconds=evaluation_seconds,
        evaluation=evaluation,validation_rows=len(subset))
    (out/'history.jsonl').write_text(json.dumps(row,allow_nan=False)+'\n')
    c.write(out/'report.json',dict(status='PASS',meaning='one-epoch speed pilot, not convergence evidence',
        row=row,checkpoint=str(checkpoint),checkpoint_sha256=c.sha(checkpoint),
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))
    guard();(out/'DONE').touch();print('PILOT_DONE',json.dumps(row),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['verify','benchmark','pilot']);args=parser.parse_args()
    guard();protocol=json.loads((ROOT/'protocol.json').read_text());cfg=protocol['pretraining']
    job=os.environ['SLURM_JOB_ID'];base=ROOT/'results'/job;out=base/args.stage
    if args.stage!='verify':
        check=json.loads((base/'verify/equivalence.json').read_text())
        assert check['status']=='PASS' and check['manifest_sha256']==c.sha(ROOT/'manifest.json')
    if args.stage=='pilot':
        speed=json.loads((base/'benchmark/benchmark.json').read_text())
        if speed['speed_ratio']<1.1:
            c.write(base/'PILOT_SKIPPED.json',dict(reason='Less than10 percent speedup',benchmark=speed));return
    out.mkdir(parents=True,exist_ok=False)
    lock=exclusive_gpu(out)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    frames={s:pd.read_csv(SOURCE/f'inputs/pretraining_{s}.csv',float_precision='round_trip') for s in ['train','validation']}
    frame=frames['train'] if args.stage!='pilot' else pd.concat([frames['train'],frames['validation']],ignore_index=True)
    features=c.Features();c.write(out/'cpu_cache.json',features.prime({'input':frame}))
    inputs=PreparedInputs(frame,features);torch.cuda.synchronize();c.write(out/'prepared_inputs.json',inputs.info)
    if args.stage=='verify':verify(cfg,frame,features,inputs,out)
    elif args.stage=='benchmark':benchmark(cfg,frame,features,inputs,out)
    else:pilot(protocol,frames,features,inputs,out)
    guard();lock.close()


if __name__=='__main__':main()
