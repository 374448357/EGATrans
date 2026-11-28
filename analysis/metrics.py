"""Call the archived fold metrics on saved predictions; no plotting or model execution."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['classification','regression'],required=True)
    parser.add_argument('--predictions',type=Path,nargs='+',required=True,
                        help='One prediction CSV/Excel workbook or separate per-fold CSVs')
    parser.add_argument('--output',type=Path,required=True,help='New output directory')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    frame=pd.concat([
        pd.read_excel(p,sheet_name='预测结果',engine='openpyxl') if p.suffix.lower()=='.xlsx'
        else pd.read_csv(p,float_precision='round_trip')
        for p in args.predictions],ignore_index=True)
    score='prediction_score' if args.task=='classification' else 'prediction_value'
    assert {'original_row_index','fold','y','selected_epoch',score}<=set(frame.columns)
    assert frame.original_row_index.is_unique,'Duplicate test rows; do not concatenate different models'
    assert frame.fold.isin(range(5)).all()
    assert np.isfinite(frame[['y',score]].to_numpy(float)).all()
    if args.task=='classification':
        assert frame.y.isin([0,1]).all() and frame[score].between(0,1).all()
        if 'prediction_label' in frame:
            assert np.array_equal(frame.prediction_label,(frame[score]>=.5).astype(int))
    rows=[]
    for fold,part in frame.groupby('fold',sort=True):
        assert part.selected_epoch.nunique()==1,'A fold must use one checkpoint'
        rows.append(dict(fold=int(fold),n=len(part),epoch=int(part.selected_epoch.iloc[0]),
                         **metrics(args.task,part.y,part[score])))
    result=pd.DataFrame(rows);complete=set(result.fold)==set(range(5))
    args.output.mkdir(parents=True,exist_ok=False)
    result.to_csv(args.output/'per_fold_metrics.csv',index=False)
    if complete:
        names=list(metrics(args.task,part.y,part[score]))
        assert result[names].notna().all().all(),'Undefined fold metric; cannot silently omit a fold'
        pd.DataFrame([dict(metric=k,mean=result[k].mean(),sample_SD=result[k].std(ddof=1),n_folds=5)
                      for k in names]).to_csv(args.output/'fivefold_mean_SD.csv',index=False)
    (args.output/'audit.json').write_text(json.dumps(dict(task=args.task,folds=len(rows),
        complete_fivefold=complete,inputs={str(p):sha(p) for p in args.predictions},
        limitation='Sample SD is not 95% CI; test-selected exploratory checkpoints retain selection bias'),indent=2),encoding='utf-8')
    print(args.output)

if __name__=='__main__':main()
