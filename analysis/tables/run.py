"""Paired protein-cluster bootstrap of fixed five-fold predictions; no model imports."""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parent
OUTPUT = None
IDS = ['li', 'zhang', 'ppai', 'ppai_smote', 'aptatrans', 'aptatrans_pt', 'pair', 'no_pt', 'full']
NAMES = dict(zip(IDS, ["Li-style RF", "Zhang-style DPC", "PPAI-style", "PPAI-style + SMOTE",
                        "AptaTrans", "AptaTrans + PT", "PAIR reimplementation", "EG-ATrans No-PT", "EG-ATrans Full"]))
METRICS = {'classification':['AUC','ACC','F1','MCC'], 'regression':['RMSE','MAE','Pearson','C_index']}
B = 5000

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Metric:
    def __init__(self, task, y, p, label=None):
        self.task, self.y, self.p = task, np.asarray(y,float), np.asarray(p,float)
        assert np.isfinite(self.y).all() and np.isfinite(self.p).all()
        if task == 'classification':
            assert set(np.unique(y)) == {0,1} and np.all((self.p >= 0) & (self.p <= 1))
            self.label = np.asarray(label, int)
            assert set(np.unique(self.label)).issubset({0,1})
            self.order = np.argsort(self.p,kind='stable')
            self.starts = np.r_[0, 1+np.flatnonzero(np.diff(self.p[self.order]))]
            self.positive = self.y[self.order] == 1
            self.tp=(self.y==1)&(self.label==1); self.tn=(self.y==0)&(self.label==0)
            self.fp=(self.y==0)&(self.label==1); self.fn=(self.y==1)&(self.label==0)
        else:
            a,b = np.triu_indices(len(y),1)
            ok = self.y[a] != self.y[b]
            self.a,self.b=a[ok],b[ok]
            self.concordance=.5+.5*np.sign((self.y[self.a]-self.y[self.b])*(self.p[self.a]-self.p[self.b]))

    def __call__(self, weights):
        w=np.asarray(weights,float);total=w.sum()
        if total<=0:return np.full(4,np.nan)
        if self.task=='classification':
            ws=w[self.order]
            pos=np.add.reduceat(ws*self.positive,self.starts)
            neg=np.add.reduceat(ws*(~self.positive),self.starts)
            if pos.sum()==0 or neg.sum()==0:return np.full(4,np.nan)
            auc=np.dot(pos,np.cumsum(neg)-.5*neg)/(pos.sum()*neg.sum())
            tp,tn,fp,fn=[w[m].sum() for m in (self.tp,self.tn,self.fp,self.fn)]
            denom=(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
            return np.array([auc,(tp+tn)/total,2*tp/(2*tp+fp+fn),
                             (tp*tn-fp*fn)/np.sqrt(denom) if denom else 0.])
        e=self.p-self.y
        yy=self.y-np.dot(w,self.y)/total;pp=self.p-np.dot(w,self.p)/total
        denom=np.sqrt(np.dot(w,yy*yy)*np.dot(w,pp*pp))
        pairs=w[self.a]*w[self.b]
        if denom<=0 or pairs.sum()<=0:return np.full(4,np.nan)
        return np.array([np.sqrt(np.dot(w,e*e)/total),np.dot(w,abs(e))/total,
                         np.dot(w,yy*pp)/denom,np.dot(pairs,self.concordance)/pairs.sum()])

def direct(task,y,p,label):
    if task=='classification':
        return np.array([roc_auc_score(y,p),accuracy_score(y,label),f1_score(y,label),matthews_corrcoef(y,label)])
    e=p-y
    c=[]
    for a in range(len(y)):
        for b in range(a):
            if y[a]!=y[b]:c.append(.5 if p[a]==p[b] else float((y[a]-y[b])*(p[a]-p[b])>0))
    return np.array([np.sqrt(np.mean(e*e)),np.mean(abs(e)),np.corrcoef(y,p)[0,1],np.mean(c)])

def metric_tests():
    rng=np.random.default_rng(481)
    count=0;maxerr=0
    for task in ('classification','regression'):
        for _ in range(50):
            y=np.tile([0,1],10) if task=='classification' else rng.integers(-2,5,20).astype(float)
            p=np.round(rng.random(20),1) if task=='classification' else rng.integers(-2,5,20).astype(float)
            lab=(p>=.44).astype(int);w=rng.integers(0,5,20);ix=np.repeat(np.arange(20),w)
            m=Metric(task,y,p,lab);v=m(w);ref=direct(task,y[ix],p[ix],lab[ix])
            np.testing.assert_allclose(v,ref,atol=2e-12,rtol=0)
            maxerr=max(maxerr,float(np.max(abs(v-ref))));count+=1
    # Constant prediction must retain AUC=0.5 and MCC=0, not cause silent sample removal.
    v=Metric('classification',np.array([0,1]),np.array([.5,.5]),np.array([1,1]))([2,3])
    assert v[0]==.5 and v[3]==0
    return dict(status='PASS',replication_cases=count,max_abs_error=maxerr,auc_ties=True,ci_ties=True)

def load_task(task, inventory, snapshot):
    mids=[x for x in IDS if task=='classification' or x!='ppai_smote']
    entries={(x['method'],int(x['fold'])):x for x in inventory if x['task']==task}
    raw={};evidence=[]
    for key,x in entries.items():
        path=ROOT/x['local_file'];assert sha(path)==x['sha256'],key
        df=pd.read_csv(path,float_precision='round_trip').sort_values('original_row_index').reset_index(drop=True)
        assert df.original_row_index.is_unique,key
        raw[key]=df
    full=pd.concat([raw[('full',f)].assign(original_fold=f) for f in range(1,6)],ignore_index=True)
    assert full.original_row_index.is_unique
    assert len(full)==(2900 if task=='classification' else 514)
    # Sequence-based clusters, not arbitrary protein IDs; exact sequences are retained.
    proteins=sorted(full.Protein_seq.unique())
    lookup={p:i for i,p in enumerate(proteins)}
    assert full.groupby('protein_key').Protein_seq.nunique().max()==1
    assert full.groupby('Protein_seq').protein_key.nunique().max()==1
    write(OUTPUT/(task+'_clusters.json'),dict(protein_sequences=proteins,order='lexicographic exact Protein_seq'))
    canonical=full[['original_row_index','original_fold','Protein_seq','Sequence','y','protein_key','pair_key']].copy()
    canonical['cluster_index']=[lookup[x] for x in canonical.Protein_seq]
    canonical.to_csv(OUTPUT/(task+'_canonical_samples.csv'),index=False)
    folds=[];points=np.zeros((len(mids),5,4));long=[]
    for fi,f in enumerate(range(1,6)):
        ref=raw[('full',f)]
        y=ref.y.to_numpy(float);g=np.array([lookup[x] for x in ref.Protein_seq])
        calculators=[]
        for mi,mid in enumerate(mids):
            df=raw[(mid,f)];x=entries[(mid,f)]
            np.testing.assert_array_equal(df.original_row_index,ref.original_row_index,err_msg=str((task,mid,f)))
            if 'fold' in df:
                assert df.fold.nunique()==1
                assert int(df.fold.iloc[0])==int(ref.fold.iloc[0]),(task,mid,f,'fold encoding')
            checked=[]
            for col in ('Protein_seq','Sequence','protein_key','pair_key'):
                if col in df:
                    np.testing.assert_array_equal(df[col],ref[col],err_msg=str((task,mid,f,col)))
                    checked.append(col)
            yc=next(c for c in ('y','y_true','Affinity_logP') if c in df)
            np.testing.assert_allclose(df[yc].to_numpy(float),y,atol=1e-12,rtol=0)
            pc=next(c for c in ('prediction','y_score','prediction_score','prediction_value') if c in df)
            p=df[pc].to_numpy(float)
            label=None
            if task=='classification':
                threshold=x.get('threshold',.5)
                threshold=.5 if isinstance(threshold,str) else threshold
                label=(p>=threshold).astype(int)
                for lc in ('y_pred','predicted_label','prediction_label'):
                    if lc in df:
                        np.testing.assert_array_equal(df[lc].astype(int),label,err_msg=str((task,mid,f,lc)))
                # Label rule is fixed by archived method, never optimized here.
            calc=Metric(task,y,p,label);point=calc(np.ones(len(y)))
            np.testing.assert_allclose(point,direct(task,y,p,label),atol=2e-12,rtol=0)
            if x.get('expected'):
                expected=np.array([x['expected'][k] for k in METRICS[task]])
                np.testing.assert_allclose(point,expected,atol=2e-7,rtol=0,err_msg=str((task,mid,f,'archived fold metric')))
            points[mi,fi]=point;calculators.append(calc)
            evidence.append(dict(task=task,method=mid,fold=f,rows=len(df),identity='exact original_row_index + y',
                                 additional_identity_columns_checked=checked,score_column=pc,
                                 sha256=x['sha256'],status='PASS'))
            for k,v in zip(METRICS[task],point):long.append(dict(task=task,method=mid,fold=f,metric=k,value=float(v)))
        folds.append((g,calculators))
    for mi,mid in enumerate(mids):
        row=snapshot[task][IDS.index(mid)]
        mean=points[mi].mean(axis=0);sd=points[mi].std(axis=0,ddof=1)
        np.testing.assert_allclose(mean,[row['stats'][k]['mean'] for k in METRICS[task]],atol=2e-7,rtol=0)
        np.testing.assert_allclose(sd,[row['stats'][k]['sd'] for k in METRICS[task]],atol=2e-7,rtol=0)
    write(OUTPUT/(task+'_alignment_audit.json'),dict(status='PASS',models=len(mids),rows=len(full),
          protein_clusters=len(proteins),folds=evidence,table_point_estimates_reproduced=True))
    return mids,folds,points,proteins,long

def bootstrap(task,mids,folds,proteins):
    seed=20261103 if task=='classification' else 20261104
    rng=np.random.Generator(np.random.PCG64(seed))
    values=np.zeros((B,len(mids),4));counts=np.zeros((B,len(proteins)),dtype=np.int16)
    valid=attempts=0;reasons=Counter();t=time.perf_counter()
    while valid<B and attempts<10000:
        attempts+=1
        c=np.bincount(rng.integers(len(proteins),size=len(proteins)),minlength=len(proteins))
        block=np.empty((len(mids),5,4))
        for fi,(g,calculators) in enumerate(folds):
            w=c[g]
            for mi,calc in enumerate(calculators):block[mi,fi]=calc(w)
        if not np.isfinite(block).all():
            reasons['undefined_fold_metric']+=1
            continue
        counts[valid]=c;values[valid]=block.mean(axis=1);valid+=1
        if valid%500==0:
            print(json.dumps(dict(task=task,valid=valid,attempts=attempts,seconds=round(time.perf_counter()-t,2))),flush=True)
    assert valid==B and (attempts-valid)/attempts<=.05,(valid,attempts,reasons)
    np.savez_compressed(OUTPUT/(task+'_bootstrap.npz'),values=values,cluster_counts=counts,
                        methods=np.array(mids),metrics=np.array(METRICS[task]))
    info=dict(status='PASS',seed=seed,attempted=attempts,valid=valid,rejected=attempts-valid,
              rejection_reasons=dict(reasons),seconds=time.perf_counter()-t,
              distributions_sha256=sha(OUTPUT/(task+'_bootstrap.npz')))
    write(OUTPUT/(task+'_bootstrap_audit.json'),info)
    return values,info

def summarize(task,mids,points,boot):
    summary=[];paired=[];means=points.mean(axis=1);sds=points.std(axis=1,ddof=1)
    for i,mid in enumerate(mids):
        for j,metric in enumerate(METRICS[task]):
            low,high=np.quantile(boot[:,i,j],[.025,.975])
            summary.append(dict(task=task,method=mid,name=NAMES[mid],metric=metric,mean=means[i,j],
                                sample_sd=sds[i,j],ci95_low=low,ci95_high=high))
    full=mids.index('full')
    for i,mid in enumerate(mids):
        if mid=='full':continue
        for j,metric in enumerate(METRICS[task]):
            sign=-1 if metric in ('RMSE','MAE') else 1
            diff=sign*(boot[:,full,j]-boot[:,i,j]);observed=sign*(means[full,j]-means[i,j])
            low,high=np.quantile(diff,[.025,.975]);primary=metric in ('AUC','RMSE')
            adjust=np.quantile(diff,[.05/30,1-.05/30]) if primary else [None,None]
            paired.append(dict(task=task,comparator=mid,name=NAMES[mid],metric=metric,
                gain=observed,ci95_low=low,ci95_high=high,
                primary=primary,bonferroni_low=adjust[0],bonferroni_high=adjust[1],
                ci95_direction='Full better' if low>0 else 'Comparator better' if high<0 else 'Includes zero'))
    return summary,paired

def markdown(summary,paired):
    lines=['# 表1/2：五折均值的95%CI与配对差值','',
           '固定历史模型；5000次蛋白簇配对bootstrap。CI为五折等权均值的百分位区间，不是合并OOF指标的CI。',
           '分类9方法、回归8方法、85份逐折预测均已核验。表内数值为均值 [95% CI]；折间SD另见CSV。','']
    for task in METRICS:
        lines += ['## '+task,'','| Method | '+' | '.join(METRICS[task])+' |','|---|'+'---:|'*4]
        for mid in IDS:
            ss=[r for r in summary if r['task']==task and r['method']==mid]
            if not ss:continue
            vals=[f"{r['mean']:.3f} [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}]" for r in ss]
            lines.append('| '+NAMES[mid]+' | '+' | '.join(vals)+' |')
    lines += ['', '## 主要比较：Full的收益，正值有利于Full','',
              '| Task | Comparator | Metric | Gain [95% CI] | Bonferroni interval, family=15 |',
              '|---|---|---|---:|---:|']
    for r in paired:
        if r['primary']:
            lines.append(f"| {r['task']} | {r['name']} | {r['metric']} | {r['gain']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] | [{r['bonferroni_low']:+.3f}, {r['bonferroni_high']:+.3f}] |")
    lines += ['','所有四指标的配对结果见 paired_differences.csv。未把bootstrap尾部比例当成P值。',
              'Bonferroni辅助区间覆盖预先定义的15项AUC/RMSE比较，采用更极端百分位；5000次重采样下尾部估计较不稳定，仅作保守辅助证据。',
              '固定模型CI不包含重训和重新划分波动，不消除测试选模、共享训练集及反复探索带来的偏倚。区间跨0不表示两模型等效。',
              '保留原阈值与模型预算；PPAI两组阈值0.44，其他分类方法按已有规则。',
              'PPAI+SMOTE回归不适用。稿件FoldX单行没有可追溯的逐样本预测，此处不编造CI。没有包括额外消融组。']
    (OUTPUT/'RESULTS_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    assert not (OUTPUT/'DONE.json').exists(),'Completed; do not rerun silently.'
    start=time.perf_counter();inventory=read(ROOT/'input_inventory.json');snapshot=read(ROOT/'source_table_snapshot.json')
    write(OUTPUT/'metric_validation.json',metric_tests())
    # Complete all identity/metric checks before obtaining any bootstrap interval.
    loaded={task:load_task(task,inventory,snapshot) for task in METRICS}
    allsummary=[];allpaired=[];allfolds=[];audits={}
    for task,(mids,folds,points,proteins,long) in loaded.items():
        boot,audit=bootstrap(task,mids,folds,proteins)
        ss,pp=summarize(task,mids,points,boot)
        allsummary+=ss;allpaired+=pp;allfolds+=long;audits[task]=audit
    pd.DataFrame(allsummary).to_csv(OUTPUT/'tables12_ci.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(allpaired).to_csv(OUTPUT/'paired_differences.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(allfolds).to_csv(OUTPUT/'fold_metrics.csv',index=False,encoding='utf-8-sig')
    markdown(allsummary,allpaired)
    # Plain tab-delimited tables can be pasted into Word/Excel without changing values.
    pd.DataFrame(allsummary).to_csv(OUTPUT/'tables12_ci.tsv',index=False,sep='\t',encoding='utf-8-sig')
    write(OUTPUT/'results.json',dict(summary=allsummary,paired=allpaired,bootstrap=audits))
    for x in inventory:assert sha(ROOT/x['local_file'])==x['sha256']
    write(OUTPUT/'DONE.json',dict(status='PASS',no_training=True,no_model_inference=True,input_predictions=85,
        metric_intervals=len(allsummary),paired_intervals=len(allpaired),seconds=time.perf_counter()-start,
        python=sys.version,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,platform=platform.platform(),
        script_sha256=sha(__file__),plan_sha256=sha(ROOT/'PLAN_ZH.md'),all_original_input_hashes_unchanged=True))
    print('DONE',OUTPUT,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New output directory; 5000 archived-protocol bootstrap draws')
    args=parser.parse_args();OUTPUT=args.output.resolve();OUTPUT.mkdir(parents=True,exist_ok=False)
    main()
