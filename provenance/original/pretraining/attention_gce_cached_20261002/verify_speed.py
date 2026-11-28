"""Same-GPU input/update equivalence and bounded old/new timing."""
import gc
import importlib.util
import math
import time

import pandas as pd
import torch

import common as c
from losses import weighted_error_sum
from model import EnergyModel
from train import gradients


def update(model, features, frame, group, optimizer, scheduler, cfg):
    optimizer.zero_grad(set_to_none=True)
    objective=0.
    for offset in range(0,len(group),cfg['microbatch']):
        rows=frame.iloc[group[offset:offset+cfg['microbatch']]]
        p,a=features.tensors(rows)
        pred=model(p,a)
        w=torch.tensor(rows.weight.to_numpy(),dtype=torch.float32,device='cuda')
        terms=[]
        for h in ('delta','E'):
            y=torch.tensor(rows['y_'+h].to_numpy(),dtype=torch.float32,device='cuda')
            terms.append(weighted_error_sum(pred[h],y,w,cfg['q']))
            # Retain old telemetry synchronizations in both timing arms.
            float(terms[-1].detach())
            float((w*(pred[h]-y).square()).sum().detach())
        loss=sum(terms)/2/len(group)
        assert torch.isfinite(loss)
        loss.backward()
        objective+=float(loss.detach())
    norm=gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return objective,norm


def setup(cfg,n):
    c.seed(cfg['seed'])
    model=EnergyModel('dual').cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=c.scheduler(optimizer,cfg['epochs']*math.ceil(n/cfg['effective_batch']),cfg['lr'],cfg['warmup'])
    c.seed(cfg['seed'])
    return model,optimizer,scheduler


def check(protocol,out):
    torch.use_deterministic_algorithms(True)
    cfg=protocol['pretraining']
    source=c.ROOT.parent/'attention_gce_full_20261001'
    spec=importlib.util.spec_from_file_location('old_common',source/'common.py')
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    frame=pd.read_csv(c.ROOT/'inputs/pretraining_train.csv',float_precision='round_trip')
    legacy,cached=old.Features(),c.Features()
    prep=cached.prime({'train':frame})
    c.seed(cfg['seed'])
    order=torch.randperm(len(frame)).tolist()
    groups=[order[:32],order[32:64],order[-9:]]
    for group in groups:
        for start in range(0,len(group),cfg['microbatch']):
            rows=frame.iloc[group[start:start+cfg['microbatch']]]
            original=legacy.tensors(rows)
            optimized=cached.tensors(rows)
            for x,y in zip(original,optimized):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
    models=[]
    values=[]
    for features in (legacy,cached,legacy):
        model,opt,scheduler=setup(cfg,len(frame))
        trace=[]
        for group in groups:
            trace.append(update(model,features,frame,group,opt,scheduler,cfg))
        models.append((model,opt,scheduler))
        values.append(trace)
    comparisons={}
    rtol,atol=1e-5,1e-6
    failures=[]
    for index,label in [(1,'cached_vs_original'),(2,'original_repeat_vs_original')]:
        if not torch.allclose(torch.tensor(values[0],dtype=torch.float64),
                              torch.tensor(values[index],dtype=torch.float64),rtol=rtol,atol=atol):
            failures.append(label+': loss or gradient norm')
        differences={}
        for category,pairs in [
            ('parameters',zip(models[0][0].state_dict().values(),models[index][0].state_dict().values())),
            ('gradients',((left.grad,right.grad) for left,right in
                          zip(models[0][0].parameters(),models[index][0].parameters()) if left.grad is not None)),
            ('optimizer',((left[key],right[key]) for left,right in
                          zip(models[0][1].state.values(),models[index][1].state.values()) for key in left))]:
            maximum=0.
            for left,right in pairs:
                if not torch.allclose(left,right,rtol=rtol,atol=atol):
                    failures.append(label+': '+category)
                maximum=max(maximum,float((left-right).abs().max()))
            differences[category+'_max_absolute_difference']=maximum
        comparisons[label]=differences
    c.write(out/'equivalence.json',dict(status='FAIL' if failures else 'PASS',input_tensors_exact=True,
        loss_gradient_update_and_optimizer_within_tolerance=not failures,rtol=rtol,atol=atol,
        deterministic_verification=True,
        reference_reference_control=True,comparisons=comparisons,traces=values,
        updates=3,group_sizes=[32,32,9],seed=cfg['seed'],failures=failures))
    assert not failures,failures
    torch.use_deterministic_algorithms(False)
    del models,model,opt,scheduler
    gc.collect()
    torch.cuda.empty_cache()
    timings=[]
    steps=128
    for label,features in [('original',legacy),('cached',cached)]:
        model,opt,scheduler=setup(cfg,len(frame))
        update(model,features,frame,order[:32],opt,scheduler,cfg)
        torch.cuda.synchronize()
        start=time.perf_counter()
        before=features.protein.cache_info()
        for step in range(1,steps+1):
            group=order[step*32:(step+1)*32]
            update(model,features,frame,group,opt,scheduler,cfg)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        after=features.protein.cache_info()
        timings.append(dict(loader=label,updates=steps,rows=steps*32,seconds=elapsed,
            rows_per_second=steps*32/elapsed,protein_cache_misses=after.misses-before.misses))
        del model,opt,scheduler
        gc.collect()
        torch.cuda.empty_cache()
    c.write(out/'benchmark.json',dict(status='PASS',device=torch.cuda.get_device_name(),
        timings=timings,cache_preparation=prep,speed_ratio=timings[0]['seconds']/timings[1]['seconds'],
        deterministic_algorithms=False,cublas_workspace_config=':4096:8',
        caution='Short ordered same-GPU comparison, not a full-epoch speed guarantee'))
    print('EQUIVALENCE_PASS_BENCHMARK',timings,flush=True)
    legacy.protein.cache_clear()
    cached.protein.cache_clear()
    cached.rna.cache_clear()
    del legacy,cached,frame
    gc.collect()
