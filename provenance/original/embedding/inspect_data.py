"""Read-only inventory of pseudo-label targets/confidence and joint-fold overlap."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
DATA=PROJECT/'DataSets/AffinityData'
BASE=PROJECT/'review/baseline_reproduction'
REG=PROJECT/'review/table2_regression_cv_20260916'


def canonical(value,rna=False):
    value=''.join(str(value).upper().split())
    return value.replace('T','U') if rna else value


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


tests=[]
for fold in range(1,6):
    cls_path=BASE/'split_audit_20260913/isolated_cv'/('fold_%s'%fold)/'aptamerbase.xlsx'
    cls=pd.read_excel(cls_path)
    cls=cls[cls.Dataset.eq('test dataset')]
    reg_path=REG/'inputs'/('test_%s.csv'%fold)
    reg=pd.read_csv(reg_path)
    proteins=set(cls['Protein sequence'].map(canonical))|set(reg.Protein_seq.map(canonical))
    aptamers=set(cls['DNA/RNA sequence'].map(lambda x:canonical(x,True)))|set(reg.Sequence.map(lambda x:canonical(x,True)))
    aptamers |= {a[::-1] for a in aptamers}
    tests.append(dict(fold=fold,proteins=proteins,aptamers=aptamers,
        classification_rows=len(cls),regression_rows=len(reg),
        classification_file=str(cls_path),classification_sha256=sha(cls_path),
        regression_file=str(reg_path),regression_sha256=sha(reg_path)))

inventory=[]
for path in sorted(DATA.glob('*muta*')):
    if path.suffix not in ['.csv','.xlsx']:
        continue
    started=time.perf_counter()
    df=pd.read_csv(path) if path.suffix=='.csv' else pd.read_excel(path)
    item=dict(path=str(path),sha256=sha(path),rows=len(df),columns=list(df.columns))
    if 'inplaced_energy' in df:
        values=pd.to_numeric(df.inplaced_energy,errors='coerce')
        item['energy']=dict(finite=int(np.isfinite(values).sum()),nonpositive=int((values<=0).sum()),
            quantiles={str(k):float(v) for k,v in values.quantile([0,.01,.5,.99,1]).items()})
    if 'ipTM' in df:
        values=pd.to_numeric(df.ipTM,errors='coerce')
        item['ipTM']=dict(missing=int(values.isna().sum()),outside_zero_one=int(((values<0)|(values>1)).sum()),
            unique=int(values.nunique()),quantiles={str(k):float(v) for k,v in values.quantile([0,.01,.5,.99,1]).items()},
            original_weight_counts={str(w):int(np.sum(np.where(values>.4,.4,np.where(values>.25,.25,.1))==w)) for w in [.1,.25,.4]})
    if {'TargetID','Apta_index'}.issubset(df.columns):
        parents=df.TargetID.astype(str)+'|'+df.Apta_index.astype(str)
        item['parent_groups']=int(parents.nunique())
        if 'ipTM' in df:
            item['parents_with_multiple_iptm']=int(df.groupby(parents).ipTM.nunique().gt(1).sum())
    else:
        parents=None
    if {'Protein_seq','inplaced_Sequence','ipTM'}.issubset(df.columns) and parents is not None:
        protein=df.Protein_seq.map(canonical)
        aptamer=df.inplaced_Sequence.map(lambda x:canonical(x,True))
        item['unique_proteins']=int(protein.nunique())
        item['unique_pairs']=int(pd.DataFrame({'p':protein,'a':aptamer}).drop_duplicates().shape[0])
        folds=[]
        for test in tests:
            direct=protein.isin(test['proteins'])|aptamer.isin(test['aptamers'])
            excluded=set(parents[direct])
            keep=~parents.isin(excluded)
            folds.append(dict(fold=test['fold'],remaining_rows=int(keep.sum()),
                remaining_parents=int(parents[keep].nunique()),excluded_rows=int((~keep).sum()),
                retained_iptm_values=int(df.loc[keep,'ipTM'].nunique()),
                retained_weight_counts={str(w):int(np.sum(np.where(df.loc[keep,'ipTM']>.4,.4,
                    np.where(df.loc[keep,'ipTM']>.25,.25,.1))==w)) for w in [.1,.25,.4]}))
        item['joint_test_exclusion_by_fold']=folds
    item['seconds']=time.perf_counter()-started
    inventory.append(item)
    print(json.dumps(item,ensure_ascii=False),flush=True)
clean_tests=[{k:v for k,v in test.items() if k not in ['proteins','aptamers']} for test in tests]
(ROOT/'data_inventory.json').write_text(json.dumps(dict(candidates=inventory,folds=clean_tests),ensure_ascii=False,indent=2),encoding='utf-8')
print('READ_ONLY_AUDIT_DONE',flush=True)
