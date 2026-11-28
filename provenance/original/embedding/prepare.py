"""Prepare joint-fold exclusions without touching original data or checkpoints."""
import ast
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import esm

import common as c

assert not (c.ROOT / 'manifest.json').exists(), 'Already frozen'
inputs = c.ROOT / 'inputs'
inputs.mkdir(exist_ok=True)
source = c.ROOT / 'source'
source.mkdir(exist_ok=True)
eg = source / 'egatrans'
eg.mkdir(exist_ok=True)
shutil.copytree(c.REG / 'source/egatrans/Network', eg / 'Network',
                ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
for name in ['utils.py', 'loss_myself.py', 'metrics.py']:
    shutil.copy2(c.REG / 'source/egatrans' / name, eg / name)
shutil.copytree(Path(esm.__file__).resolve().parent, source / 'esm',
                ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)

originals = []
tasks, sequences, fold_counts = {}, {}, []
for task in ['classification', 'regression']:
    tasks[task] = {}
    for fold in range(1,6):
        if task == 'classification':
            path = c.BASE / 'split_audit_20260913/isolated_cv' / ('fold_%s'%fold) / 'aptamerbase.xlsx'
            raw = pd.read_excel(path)
            frame = raw.rename(columns={'Protein sequence':'Protein_seq','DNA/RNA sequence':'Sequence'})
            frame['y'] = frame['Class label'].map({'positive':1,'negative':0})
            frame['fold'] = fold
            subsets = {s:frame[frame.Dataset.eq(d)].copy() for s,d in
                       [('train','training dataset'),('test','test dataset')]}
            originals.append(path)
        else:
            subsets = {}
            for split in ['train','test']:
                path = c.REG / 'inputs' / ('%s_%s.csv'%(split,fold))
                subsets[split] = pd.read_csv(path, float_precision='round_trip')
                subsets[split]['y'] = subsets[split].Affinity_logP
                originals.append(path)
        for split, frame in subsets.items():
            assert np.isfinite(frame.y).all()
            frame['protein_key'] = frame.Protein_seq.map(c.canonical)
            frame['aptamer_key'] = frame.Sequence.map(lambda x:c.canonical(x,True))
            frame['pair_key'] = frame.protein_key+'|'+frame.aptamer_key.map(lambda x:min(x,x[::-1]))
            frame['embedding_key'] = frame.Protein_seq.map(c.key)
            frame.to_csv(inputs / ('%s_%s_%s.csv'%(task,split,fold)), index=False, float_format='%.17g')
            sequences.update({c.key(p):c.canonical(p) for p in frame.Protein_seq})
        assert set(subsets['train'].pair_key).isdisjoint(subsets['test'].pair_key)
        assert set(subsets['train'].original_row_index).isdisjoint(subsets['test'].original_row_index)
        tasks[task][fold] = subsets
        fold_counts.append(dict(task=task,fold=fold,train=len(subsets['train']),test=len(subsets['test'])))
    records = pd.concat([tasks[task][f]['test'] for f in range(1,6)]).sort_values('original_row_index').reset_index(drop=True)
    assert records.original_row_index.is_unique
    assert len(records) == (2900 if task == 'classification' else 514)
    records.to_csv(inputs / ('%s_records.csv'%task), index=False,float_format='%.17g')
    for i,col in enumerate(['protein_key','aptamer_key']):
        ids, groups = pd.factorize(records[col],sort=True)
        draws = np.random.RandomState(20260916+i).randint(len(groups),size=(2000,len(groups)))
        counts = np.array([np.bincount(x,minlength=len(groups)) for x in draws],dtype=np.int32)
        np.savez_compressed(inputs / ('%s_%s_draws.npz'%(task,col)),counts=counts,group_ids=ids)

pseudo_path = c.PROJECT / 'DataSets/AffinityData/muta_data_1700_iptm_gt_025_ipTM.csv'
pseudo = pd.read_csv(pseudo_path,float_precision='round_trip')
originals.append(pseudo_path)
pseudo['source_row_index'] = np.arange(len(pseudo))
pseudo['parent_key'] = pseudo.TargetID.astype(str)+'|'+pseudo.Apta_index.astype(str)
pseudo['protein_key'] = pseudo.Protein_seq.map(c.canonical)
pseudo['aptamer_key'] = pseudo.inplaced_Sequence.map(lambda x:c.canonical(x,True))
assert (pseudo.inplaced_energy>0).all() and np.isfinite(pseudo.inplaced_energy).all()
assert pseudo.ipTM.between(0,1).all()
assert pseudo.groupby('parent_key').ipTM.nunique().eq(1).all()
pretraining = []
for fold in range(1,6):
    tests = pd.concat([tasks[t][fold]['test'] for t in tasks])
    proteins = set(tests.protein_key)
    aptamers = set(tests.aptamer_key) | set(tests.aptamer_key.str[::-1])
    direct = pseudo.protein_key.isin(proteins) | pseudo.aptamer_key.isin(aptamers)
    parents = set(pseudo.loc[direct,'parent_key'])
    clean = pseudo[~pseudo.parent_key.isin(parents)].copy()
    excluded = pseudo[pseudo.parent_key.isin(parents)].copy()
    assert len(clean)>0 and not clean.protein_key.isin(proteins).any()
    assert not clean.aptamer_key.isin(aptamers).any()
    clean['Sequence'] = clean.inplaced_Sequence
    clean['y'] = np.log10(clean.inplaced_energy)
    clean['embedding_key'] = clean.Protein_seq.map(c.key)
    clean['original_row_index'] = clean.source_row_index
    clean['fold'] = fold
    clean['weight'] = np.where(clean.ipTM>.4,.4,np.where(clean.ipTM>.25,.25,.1))
    assert clean.weight.nunique()==2
    clean.to_csv(inputs / ('pretraining_%s.csv'%fold),index=False,float_format='%.17g')
    excluded.to_csv(inputs / ('pretraining_excluded_%s.csv'%fold),index=False,float_format='%.17g')
    sequences.update({c.key(p):c.canonical(p) for p in clean.Protein_seq})
    pretraining.append(dict(fold=fold,rows=len(clean),parents=clean.parent_key.nunique(),
        excluded_rows=len(excluded),weight_counts={str(k):int(v) for k,v in clean.weight.value_counts().items()}))
c.write(inputs/'proteins.json',sequences)
weights = Path('/public/home/yangxing/.cache/torch/hub/checkpoints/esm2_t36_3B_UR50D.pt')
contact = weights.with_name('esm2_t36_3B_UR50D-contact-regression.pt')
c.write(inputs/'backbone.json',dict(path=str(weights),sha256=c.sha(weights),
    contact_path=str(contact),contact_sha256=c.sha(contact),model='esm2_t36_3B_UR50D',layer=33,
    width=2560,max_residues=1022,dtype='float32',training=False))
c.write(c.ROOT/'protocol.json',dict(
    model='transform_seq_linear',seed=3,fold_specific_pretraining_models=5,finetuning_runs=10,
    pretraining=dict(epochs=30,batch_size=32,lr=.001,eta_min=1e-6,l2=1e-6,q=.7,
        target='log10(inplaced_energy)',loss='mean(weight_i * (((1+squared_error_i)^q-1)/q)) + L2',
        confidence='original piecewise ipTM: .1 / .25 / .4; current >.25 dataset uses two bins',
        optimizer='Adam',scheduler='cosine once per epoch',folds=pretraining),
    classification=dict(epochs=100,batch_size=32,lr=1e-4,loss='BCEWithLogits',
        scheduler='ReduceLROnPlateau training loss; factor=.3 patience=3',optimizer='Adam',
        sampling='WeightedRandomSampler, replacement, balanced expected class mass',threshold=.5,
        initialization='strict full checkpoint load; reset final Linear(128,1) only for new classification task'),
    regression=dict(epochs=500,batch_size=32,lr=.001,eta_min=1e-6,l2=1e-5,
        loss='unchanged legacy mixup + batch-mean generalized regression error',
        optimizer='Adam',scheduler='cosine once per epoch',initialization='strict full checkpoint load'),
    folds=fold_counts,selection='fixed final epoch; no early stopping; test once after training',
    bootstrap=dict(replicates=2000,primary='protein_key',sensitivity='aptamer_key',
        interval='percentile 2.5/97.5; conditional on five fixed trained models and OOF predictions'),
    limitations=[
        'Generalized regression error is not categorical GCE. Manuscript formula must be corrected.',
        'Historical compatible architecture is not the exact three-layer transformer claimed in manuscript.',
        '2560-wide historical network requires ESM2-3B, not the manuscript ESM2-650M.',
        'All tasks use recomputed native ESM2-3B layer33 features, no layer36/layer33 mixture.',
        'Pseudo targets are log10 raw energy, not established experimental ddG.',
        'Dataset >.25 replaces earlier >.4 subset to preserve nonconstant confidence weighting.',
        'Duplicates in pseudo data retained as historical observations; excluded jointly at parent level.',
        'Exact-sequence and reverse-aptamer exclusion is not a homology/cold-target audit.',
        'Wild-type aptamer sequence is not supplied for every pseudo parent.',
        'Each fold uses seed3; five folds are not five independent random-seed replicates.',
        'Previously inspected outer folds remain exploratory, not a newly untouched holdout.',
        'Original unmasked attention and padding behavior retained; inference batches recorded.',
        'No matched scratch controls added in this requested batch; cannot isolate pretraining benefit.']))
for p in c.ROOT.glob('*.py'):
    ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
files=list(c.ROOT.glob('*.py'))+list(c.ROOT.glob('*.sbatch'))+list(source.rglob('*.py'))
files+=list(inputs.iterdir())+originals+[c.ROOT/'protocol.json']
c.write(c.ROOT/'manifest.json',{str(p):c.sha(p) for p in files})
print(json.dumps(dict(folds=fold_counts,pretraining=pretraining,unique_proteins=len(sequences)),indent=2))
