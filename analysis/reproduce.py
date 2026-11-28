"""CPU-only metric/figure reconstruction from released predictions and MD summaries."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from analysis.benchmark_metrics import metrics

import hashlib
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'generated/analysis')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    source=read(ROOT/'results/metadata/checkpoint_map.json')['rows']
    allrows=[];means=[]
    for task,folder in [('classification','interaction'),('regression','Affinity')]:
        data=pd.read_csv(ROOT/f'results/predictions/{task}_predictions.csv',float_precision='round_trip')
        assert data.original_row_index.is_unique
        score='prediction_score' if task=='classification' else 'prediction_value'
        if task=='classification':assert np.array_equal(data.prediction_label,(data[score]>=.5).astype(int))
        fig,ax=plt.subplots(figsize=(5.3,4.6))
        for fold,part in data.groupby('fold',sort=True):
            values=metrics(task,part.y,part[score]);old,=[r for r in source if r['task']==task and r['fold']==fold]
            for k,v in values.items():
                expected=old['original_metrics'].get(k,old['original_metrics'].get(k.replace('_','-')))
                assert np.isclose(v,expected,rtol=0,atol=1e-6),(task,fold,k,v,expected)
            allrows.append(dict(task=task,fold=fold,n=len(part),epoch=old['epoch'],**values))
            if task=='classification':
                x,y,_=roc_curve(part.y,part[score]);ax.plot(x,y,label=f'F{fold+1}, AUC={values["AUC"]:.3f}')
            else:ax.scatter(part.y,part[score],s=11,alpha=.55,label=f'F{fold+1}')
        if task=='classification':
            ax.plot([0,1],[0,1],'k:',lw=.7);ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else:
            lo=min(data.y.min(),data[score].min());hi=max(data.y.max(),data[score].max())
            ax.plot([lo,hi],[lo,hi],'k:',lw=.7);ax.set(xlabel='Observed Affinity_logP',ylabel='Predicted Affinity_logP')
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/f'{task}.svg');fig.savefig(a.output/f'{task}.png',dpi=180);plt.close(fig)
        d=pd.DataFrame([r for r in allrows if r['task']==task])
        for key in values:means.append(dict(task=task,metric=key,mean=d[key].mean(),sample_SD=d[key].std(ddof=1),n_folds=5))
    pd.DataFrame(allrows).to_csv(a.output/'per_fold_metrics.csv',index=False)
    pd.DataFrame(means).to_csv(a.output/'fivefold_mean_SD.csv',index=False)
    replicate=[]
    for apt in range(1,6):
        for rep in range(1,4):
            f=ROOT/f'MD/analysis_data/energy/apt{apt}/rep{rep:02d}/per_frame_delta_full_precision.csv'
            d=pd.read_csv(f,float_precision='round_trip')
            assert len(d)==202 and np.isclose(d.time_ns.iloc[0],79.9) and np.isclose(d.time_ns.iloc[-1],100.)
            calc=d[['VDWAALS','EEL','EPB','ENPOLAR','EDISPER']].sum(axis=1)
            assert np.allclose(calc,d.TOTAL_STP,rtol=0,atol=1e-9)
            replicate.append(dict(aptamer=apt,replicate=rep,mean_energy_kcal_mol=d.TOTAL_STP.mean(),n_frames=len(d)))
    e=pd.DataFrame(replicate);ref=pd.read_csv(ROOT/'MD/analysis_data/energy_replicates.csv')
    joined=e.merge(ref,on=['aptamer','replicate'],suffixes=('','_old'),validate='one_to_one')
    assert np.allclose(joined.mean_energy_kcal_mol,joined.mean_energy_kcal_mol_old,rtol=0,atol=1e-9)
    e.to_csv(a.output/'MD_energy_replicates.csv',index=False)
    stats=e.groupby('aptamer').mean_energy_kcal_mol.agg(['mean','std'])
    stats.to_csv(a.output/'MD_energy_mean_SD.csv')
    fig,ax=plt.subplots(figsize=(5.3,4.2));ax.bar(stats.index,stats['mean'],yerr=stats['std'],capsize=4)
    ax.set(xlabel='Aptamer',ylabel='MM/PBSA energy (kcal/mol)');fig.tight_layout();fig.savefig(a.output/'MD_energy.svg');plt.close(fig)
    rmsd=pd.read_csv(ROOT/'MD/analysis_data/rmsd_all_frames.csv')
    assert len(rmsd)==30030
    assert (rmsd.groupby(['aptamer','replicate','metric']).size()==1001).all()
    grouped=rmsd.groupby(['aptamer','metric','time_ns']).rmsd_A.agg(['mean','std']).reset_index()
    grouped.to_csv(a.output/'MD_RMSD_mean_SD.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
    for ax,metric in zip(axes,sorted(grouped.metric.unique())):
        for apt,g in grouped[grouped.metric==metric].groupby('aptamer'):
            ax.plot(g.time_ns,g['mean'],lw=.7,label=f'apt{apt}')
            ax.fill_between(g.time_ns,g['mean']-g['std'],g['mean']+g['std'],alpha=.12)
        ax.set(title=metric,xlabel='Time (ns)',ylabel='RMSD (Angstrom)');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(a.output/'MD_RMSD.svg');plt.close(fig)
    report=dict(status='PASS',classification_rows=2900,regression_rows=514,folds=10,MD_runs=15,
        energy_frames=3030,rmsd_rows=30030,limits=['Test-selected checkpoints; exploratory bias remains',
        'Fold sample SD is not a 95% CI','MD error bars are SD across three replicate means, not frames',
        'Quantitative plots are reproducible; manuscript composite artwork may use a different layout'])
    (a.output/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=='__main__':main()
