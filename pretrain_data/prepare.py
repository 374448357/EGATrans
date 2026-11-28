"""Rebuild full-source E/delta labels from saved Raw pairs, never from the old WT column."""
import collections
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import PDBParser

import argparse

# Set by the CLI, never inferred from the author's machine.
ROOT = CHAI = SOURCE = BENCHMARK_RECORDS = None
from labels import read_fxout, paired_deltas, minmax


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def canonical(s):
    return ''.join(str(s).upper().split())


def signature(sequence, energy):
    return canonical(sequence), Decimal(str(energy))


def original_sequence(frame, fasta):
    sequences = frame.inplaced_Sequence.map(canonical).tolist()
    lengths = {len(s) for s in sequences}
    assert len(lengths) == 1, 'Inconsistent sequence lengths within one source pair'
    # Recover the original alphabet (including T) from existing scan sequences only.
    original = ''.join(collections.Counter(column).most_common(1)[0][0] for column in zip(*sequences))
    assert original.replace('T', 'U') == canonical(fasta).replace('T', 'U'), 'Original sequence does not match saved Chai input'
    assert all(sum(a != b for a, b in zip(s, original)) <= 1 for s in sequences)
    return original


def one_parent(target, apta, frame):
    parent = CHAI / 'outputs' / (apta + '_' + target)
    fasta_path = CHAI / 'chai1_in' / parent.name
    records = list(SeqIO.parse(str(fasta_path), 'fasta'))
    assert len(records) == 2 and records[0].id == 'protein|' + target
    assert records[1].id == 'rna|' + apta
    proteins = frame.Protein_seq.map(canonical).unique()
    assert len(proteins) == 1 and proteins[0] == canonical(records[0].seq)
    original = original_sequence(frame, str(records[1].seq))
    pdb = parent / '0/pred.pdb'
    structure = PDBParser(QUIET=True).get_structure(parent.name, pdb)
    residues = list(structure[0]['B'])
    indices = [r.id[1] for r in residues]
    assert len(indices) == len(set(indices)) and all(1 <= i <= len(original) for i in indices)
    raw_path = parent / '0/Raw_0_pred.model_idx_0.fxout'
    dif_path = parent / '0/Dif_0_pred.model_idx_0.fxout'
    raw, dif = read_fxout(raw_path), read_fxout(dif_path)
    paired = paired_deltas(raw, dif)
    assert len(paired) == 4 * len(indices), 'Scan count does not match saved RNA residue order'
    score_path = parent / 'scores.model_idx_0.npz'
    with np.load(score_path) as scores:
        iptm = float(np.asarray(scores['iptm']).item())
    assert 0 <= iptm <= 1
    source_by_signature = collections.defaultdict(list)
    for row in frame.itertuples():
        source_by_signature[signature(row.inplaced_Sequence, row.inplaced_energy)].append(int(row.source_row_index))
    seen = set()
    observations = []
    for i, pair in enumerate(paired):
        residue, base = indices[i // 4], 'AGCU'[i % 4]
        candidate = original[:residue-1] + base + original[residue:]
        key = signature(candidate, raw[2*i+1]['total energy'])
        assert key in source_by_signature, 'Raw WT + candidate cannot be mapped to the original CSV'
        seen.add(key)
        observations.append(dict(parent_key=target+'|'+apta, TargetID=target, Apta_index=apta,
            Protein_seq=proteins[0], Sequence=candidate, ipTM=iptm,
            source_row_indices=';'.join(map(str, source_by_signature[key])),
            residue_index=residue, is_identity_control=candidate==original,
            raw_file=str(raw_path), **pair))
    assert seen == set(source_by_signature), 'Some original CSV rows lack an unambiguous saved energy pair'
    return observations, dict(parent_key=target+'|'+apta, source_rows=len(frame),
        raw_pairs=len(paired), original_sequence_length=len(original), ipTM=iptm,
        max_raw_dif_rounding_error=max(x['dif_abs_error'] for x in paired),
        structure_rna_residues=sorted({r.resname.strip() for r in residues}),
        source_files={str(p): sha(p) for p in [fasta_path, pdb, raw_path, dif_path, score_path]})


def grouped_split(frame):
    parents = sorted(frame.parent_key.unique())
    roots = {p: p for p in parents}
    def find(p):
        while roots[p] != p:
            roots[p] = roots[roots[p]]
            p = roots[p]
        return p
    owners = {}
    for row in frame.itertuples():
        pair = (row.Protein_seq, row.Sequence)
        if pair in owners:
            a, b = find(row.parent_key), find(owners[pair])
            roots[max(a, b)] = min(a, b)
        else:
            owners[pair] = row.parent_key
    components = sorted({find(p) for p in parents})
    assert len(components) >= 5
    perm = np.random.RandomState(3).permutation(components)
    validation = set(perm[:max(1, int(np.ceil(len(perm)*.2)))])
    split = frame.parent_key.map(lambda p: 'validation' if find(p) in validation else 'train')
    return split, dict(seed=3, validation_fraction_of_components=.2, components=len(components),
                       connected_source_pairs='Exact protein/RNA duplicates stay in the same part')


def main():
    started = time.time()
    assert not (ROOT / 'DATA_READY').exists(), 'Do not overwrite prepared data'
    audit_path = ROOT / 'data_audit.json'
    df = pd.read_csv(SOURCE, float_precision='round_trip')
    df['source_row_index'] = np.arange(len(df))
    assert len(df) == 448928
    audit = dict(source=str(SOURCE), source_sha256=sha(SOURCE), raw_source_rows=len(df),
                 parent_count=df.groupby(['TargetID','Apta_index']).ngroups,
                 status='AUDITING', resolved=[], unresolved=[], iptm_threshold_filter=False)
    inputs = ROOT / 'inputs'
    inputs.mkdir(exist_ok=True)
    observation_path = inputs / 'paired_energy_observations.csv'
    assert not observation_path.exists(), 'Refusing to overwrite partial audit; use a new attempt directory'
    first = True
    for index, ((target, apta), frame) in enumerate(df.groupby(['TargetID','Apta_index'], sort=True), 1):
        try:
            rows, report = one_parent(str(target), str(apta), frame)
            pd.DataFrame(rows).to_csv(observation_path, mode='w' if first else 'a', header=first,
                                     index=False, float_format='%.17g')
            first = False
            audit['resolved'].append(report)
        except Exception as error:
            audit['unresolved'].append(dict(TargetID=str(target), Apta_index=str(apta),
                                           source_rows=len(frame), error=str(error), error_type=type(error).__name__))
        if index % 50 == 0:
            write(audit_path, audit)
            print('AUDIT', index, '/', audit['parent_count'], 'unresolved', len(audit['unresolved']), flush=True)
    write(audit_path, audit)
    if audit['unresolved']:
        raise RuntimeError('Unresolved full-source mappings; training is blocked, no implicit exclusions')
    observations = pd.read_csv(observation_path, float_precision='round_trip')
    benchmark = pd.concat([pd.read_csv(BENCHMARK_RECORDS/(task+'_records.csv'),
                           usecols=['Protein_seq','Sequence']) for task in ['classification','regression']], ignore_index=True)
    benchmark_pairs = set(zip(benchmark.Protein_seq.map(canonical), benchmark.Sequence.map(canonical)))
    overlap = np.asarray([(canonical(p), canonical(a)) in benchmark_pairs for p,a in zip(observations.Protein_seq,observations.Sequence)])
    observations.loc[overlap].to_csv(inputs/'excluded_exact_downstream_pairs.csv',index=False,float_format='%.17g')
    kept = observations.loc[~overlap].copy()
    unique = kept.groupby(['parent_key','Sequence'],sort=True).agg(
        TargetID=('TargetID','first'),Apta_index=('Apta_index','first'),Protein_seq=('Protein_seq','first'),
        ipTM=('ipTM','first'),mutant_total_energy=('mutant_total_energy','mean'),
        wt_total_energy=('wt_total_energy','mean'),delta_total_energy=('delta_total_energy','mean'),
        observations=('pair_index','size')).reset_index()
    normalization = []
    for parent, indices in unique.groupby('parent_key').groups.items():
        record = dict(parent_key=parent,rows=len(indices))
        for head, column in [('E','mutant_total_energy'),('delta','delta_total_energy')]:
            normalized, low, high = minmax(unique.loc[indices,column])
            unique.loc[indices,'y_'+head] = normalized
            record[head+'_min'],record[head+'_max'] = low,high
        normalization.append(record)
    unique['weight'] = np.where(unique.ipTM>.4,.4,np.where(unique.ipTM>.25,.25,.1))
    unique['embedding_key'] = unique.Protein_seq.map(lambda s:hashlib.sha256(canonical(s).encode()).hexdigest())
    unique['record_id'] = [hashlib.sha256((p+'|'+a).encode()).hexdigest() for p,a in zip(unique.parent_key,unique.Sequence)]
    assert unique.record_id.is_unique
    unique['split'], split_info = grouped_split(unique)
    for split in ['train','validation']:
        unique.loc[unique.split.eq(split)].to_csv(inputs/('pretraining_'+split+'.csv'),index=False,float_format='%.17g')
    pd.DataFrame(normalization).to_csv(inputs/'normalization.csv',index=False,float_format='%.17g')
    train, val = [unique.loc[unique.split.eq(s)] for s in ['train','validation']]
    assert set(zip(train.Protein_seq,train.Sequence)).isdisjoint(zip(val.Protein_seq,val.Sequence))
    assert set(zip(unique.Protein_seq,unique.Sequence)).isdisjoint(benchmark_pairs)
    # Feature computation is a separate existing entry; retain the same protein keys.
    unique[['embedding_key','Protein_seq']].drop_duplicates().sort_values('embedding_key').to_csv(
        ROOT/'proteins.csv',index=False)
    audit.update(status='PASS', resolved_parent_count=len(audit['resolved']),
                 raw_paired_observations=len(observations), excluded_exact_pair_observations=int(overlap.sum()),
                 normalized_unique_rows=len(unique), proteins=unique.Protein_seq.nunique(),
                 train_rows=len(train),validation_rows=len(val),split=split_info,
                 confidence_weight_counts={str(k):int(v) for k,v in unique.weight.value_counts().items()},
                 source_unchanged=sha(SOURCE)==audit['source_sha256'],elapsed_seconds=time.time()-started)
    write(audit_path,audit)
    (ROOT/'DATA_READY').touch()
    print('DATA_READY',json.dumps({k:v for k,v in audit.items() if k not in ['resolved','unresolved']}),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Original muta_data_1700.csv, 448928 rows')
    parser.add_argument('--chai-root',type=Path,required=True,help='Existing chai1_in/ and outputs/ tree')
    parser.add_argument('--benchmark-records',type=Path,required=True,
                        help='Original classification_records.csv and regression_records.csv used for exact-pair exclusion')
    parser.add_argument('--output',type=Path,required=True,help='New prepared-data directory')
    args=parser.parse_args()
    SOURCE=args.source.resolve();CHAI=args.chai_root.resolve()
    BENCHMARK_RECORDS=args.benchmark_records.resolve();ROOT=args.output.resolve()
    for required in [SOURCE,CHAI/'chai1_in',CHAI/'outputs',
                     *[BENCHMARK_RECORDS/(t+'_records.csv') for t in ['classification','regression']]]:
        if not required.exists():raise FileNotFoundError(required)
    ROOT.mkdir(parents=True,exist_ok=False)
    main()
