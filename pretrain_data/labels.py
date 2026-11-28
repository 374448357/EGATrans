"""Strict parsing of saved energy pairs; no FoldX execution or sequence search."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_fxout(path):
    lines = Path(path).read_text().splitlines()
    headers = [i for i, line in enumerate(lines) if line.split('\t')[:2] == ['Pdb', 'total energy']]
    if len(headers) != 1:
        raise ValueError('Expected exactly one energy header: ' + str(path))
    start = headers[0]
    header = next(csv.reader([lines[start]], delimiter='\t'))
    records = []
    for i in range(start + 1, len(lines)):
        if not lines[i].strip():
            continue
        values = next(csv.reader([lines[i]], delimiter='\t'))
        if len(values) != len(header):
            raise ValueError('Unexpected row width at %s:%s' % (path, i + 1))
        row = dict(zip(header, values))
        row['source_line'] = i + 1
        if not np.isfinite(float(row['total energy'])):
            raise ValueError('Non-finite energy')
        records.append(row)
    return records


def precision_bound(text):
    return float(Decimal(10) ** Decimal(text).as_tuple().exponent) / 2


def paired_deltas(raw, differences):
    if len(raw) != 2 * len(differences) or not raw:
        raise ValueError('Raw/Dif record counts do not match')
    output = []
    for i, reference in enumerate(differences):
        mutant, wt = raw[2 * i:2 * i + 2]
        if mutant['Pdb'] != 'pred.pdb' or wt['Pdb'] != 'WT_pred.pdb' or reference['Pdb'] != 'pred.pdb':
            raise ValueError('Mutant/WT role or order mismatch at pair %s' % i)
        delta = float(Decimal(mutant['total energy']) - Decimal(wt['total energy']))
        tolerance = sum(precision_bound(row['total energy']) for row in [mutant, wt, reference]) + 1e-8
        discrepancy = abs(delta - float(reference['total energy']))
        if discrepancy > tolerance:
            raise ValueError('Raw mutant-WT disagrees with Dif beyond output rounding at pair %s' % i)
        output.append(dict(pair_index=i, mutant_total_energy=float(mutant['total energy']),
            wt_total_energy=float(wt['total energy']), delta_total_energy=delta,
            dif_total_energy=float(reference['total energy']), dif_abs_error=discrepancy,
            rounding_tolerance=tolerance, mutant_raw_line=mutant['source_line'],
            wt_raw_line=wt['source_line'], dif_line=reference['source_line']))
    return output


def minmax(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Empty or non-finite normalization group')
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-12:
        raise ValueError('Constant energy group; cannot construct informative 0-1 labels')
    return (values - low) / (high - low), low, high
