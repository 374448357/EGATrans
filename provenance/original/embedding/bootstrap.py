"""Identity-checked OOF metrics and conditional cluster bootstrap intervals."""
import argparse
import json
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score,f1_score,matthews_corrcoef,mean_absolute_error,mean_squared_error,roc_auc_score

import common as c

parser=argparse.ArgumentParser()
parser.add_argument('task',choices=list(c.METRICS))
args=parser.parse_args()
c.guard()
out=c.output('statistics',args.task,0)
jobs=json.loads((c.ROOT/'submissions.json').read_text())
jobs=sorted([j for j in jobs if j['task']==args.task and j['stage']=='train'],key=lambda j:j['fold'])
assert [j['fold'] for j in jobs]==list(range(1,6))
folds,frames,evidence=[],[],[]
for j in jobs:
    state=subprocess.check_output(['/opt/gridview/slurm/bin/sacct','-X','-n','-P','-j',j['job_id'],
        '-o','JobID,State,ExitCode'],universal_newlines=True)
    assert j['job_id']+'|COMPLETED|0:0' in state
    directory=c.ROOT/'results/train'/args.task/('fold_%s'%j['fold'])/j['job_id']
    assert (directory/'DONE').exists()
    report=json.loads((directory/'report.json').read_text())
    assert report['selection']=='fixed_final_epoch' and report['input_checkpoint_unchanged']
    assert c.sha(directory/'last_checkpoint.pt')==report['checkpoint_sha256']
    assert c.sha(directory/'predictions.csv')==report['predictions_sha256']
    pred=pd.read_csv(directory/'predictions.csv',float_precision='round_trip')
    test=pd.read_csv(c.ROOT/'inputs'/('%s_test_%s.csv'%(args.task,j['fold'])),float_precision='round_trip')
    for col in ['original_row_index','fold','Protein_seq','Sequence','y','embedding_key']:
        assert pred[col].tolist()==test[col].tolist(),col
    metric=c.metrics(args.task,pred.y,pred.prediction)
    for k in c.METRICS[args.task]:
        assert metric[k] is not None and abs(metric[k]-report['metrics'][k])<1e-10
    folds.append(dict(fold=j['fold'],job=j['job_id'],**metric))
    frames.append(pred)
    evidence.append(dict(job=j['job_id'],fold=j['fold'],directory=str(directory),
        checkpoint_sha256=report['checkpoint_sha256'],predictions_sha256=report['predictions_sha256']))
oof=pd.concat(frames).sort_values('original_row_index').reset_index(drop=True)
records=pd.read_csv(c.ROOT/'inputs'/('%s_records.csv'%args.task),float_precision='round_trip')
assert oof.original_row_index.is_unique
assert oof.original_row_index.tolist()==records.original_row_index.tolist()
assert oof.y.tolist()==records.y.tolist()
point=c.metrics(args.task,oof.y,oof.prediction)
if args.task=='classification':
    hard=oof.prediction>=.5
    reference=dict(AUC=roc_auc_score(oof.y,oof.prediction),ACC=accuracy_score(oof.y,hard),
        F1=f1_score(oof.y,hard),MCC=matthews_corrcoef(oof.y,hard))
else:
    reference=dict(RMSE=np.sqrt(mean_squared_error(oof.y,oof.prediction)),
        MAE=mean_absolute_error(oof.y,oof.prediction),Pearson=pearsonr(oof.y,oof.prediction)[0])
for k,v in reference.items():
    assert abs(point[k]-v)<1e-10
oof.to_csv(out/'oof_predictions.csv',index=False,float_format='%.17g')
pd.DataFrame(folds).to_csv(out/'fold_metrics.csv',index=False)
pd.DataFrame([dict(metric=k,mean=np.mean([f[k] for f in folds]),sample_std=np.std([f[k] for f in folds],ddof=1))
    for k in c.METRICS[args.task]]).to_csv(out/'fold_mean_std.csv',index=False)
intervals=[]
for group in ['protein_key','aptamer_key']:
    draws=np.load(c.ROOT/'inputs'/('%s_%s_draws.npz'%(args.task,group)))
    ids,_=pd.factorize(records[group],sort=True)
    np.testing.assert_array_equal(ids,draws['group_ids'])
    values=[]
    for counts in draws['counts']:
        metric=c.metrics(args.task,oof.y,oof.prediction,counts[ids])
        values.append([np.nan if metric[k] is None else metric[k] for k in c.METRICS[args.task]])
    values=np.asarray(values)
    assert values.shape==(2000,4)
    np.savez_compressed(out/(group+'_distribution.npz'),values=values)
    for i,k in enumerate(c.METRICS[args.task]):
        valid=values[np.isfinite(values[:,i]),i]
        assert len(valid)>=1900
        low,high=np.percentile(valid,[2.5,97.5])
        intervals.append(dict(metric=k,estimate=point[k],ci95_low=low,ci95_high=high,
            cluster=group,kind='primary' if group=='protein_key' else 'sensitivity',
            attempted_replicates=2000,valid_replicates=len(valid)))
pd.DataFrame(intervals).to_csv(out/'confidence_intervals.csv',index=False)
c.write(out/'evidence.json',evidence)
c.finish(out,dict(status='PASS',task=args.task,samples=len(oof),point=point,
    interpretation='Conditional OOF test-sample uncertainty, not CI of the five-fold mean or all training randomness'))
