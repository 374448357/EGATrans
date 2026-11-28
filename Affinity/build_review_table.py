"""Join supplied snapshots and saved predictions. No re-labelling or inference."""
from pathlib import Path
import csv
import hashlib
import json

import argparse
REPO = Path(__file__).resolve().parents[1]
ROOT = None


def read(relative):
    with (REPO / relative).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    raw = read('Affinity/data/aptadb/extracted_values.csv')
    mapping = read('Affinity/data/aptadb/processed_to_raw_mapping.csv')
    predictions = read('results/predictions/regression_predictions.csv')
    excluded = read('Affinity/results/excluded_records.csv')
    original = {r['original_row_index']: r for r in predictions + excluded}
    assert len(original) == len(mapping) == 593
    assert len(predictions) == 514 and len(excluded) == 79
    selected = {r['original_row_index'] for r in predictions}
    checkpoints = json.loads((REPO / 'Affinity/configs/checkpoints.json').read_text(encoding='utf-8'))
    weights = {str(r['fold']): r for r in checkpoints if r['task'] == 'regression'}
    rows = []
    for trace in mapping:
        index = trace['original_row_index']
        row = dict(original[index])
        assert row['Apta_index'] == trace['Apta_index']
        assert row['TargetID'] == trace['TargetID']
        assert abs(float(row['Affinity_logP']) - float(trace['Affinity_logP'])) < 1e-10
        candidates = [raw[int(i)] for i in trace['source_rows'].split(';') if i]
        assert len(candidates) == int(trace['raw_match_count'])
        row.update(analysis_status='included_in_five_fold_test' if index in selected else 'excluded',
                   raw_identity_status=trace['status'], raw_candidate_count=len(candidates),
                   raw_candidates_json=json.dumps(candidates, ensure_ascii=False),
                   source_profile='full-data seed15; pretraining peak LR1e-5; pre10',
                   raw_saved_label_matches_with_atol_1e10=any(
                       abs(float(c['Affinity_logP'])-float(row['Affinity_logP'])) <= 1e-10 for c in candidates))
        if index in selected:
            weight = weights[row['fold']]
            assert int(row['selected_epoch']) == weight['epoch']
            row.update(checkpoint=weight['checkpoint'], checkpoint_sha256=weight['sha256'],
                       selection=weight['selection'])
        else:
            for name in ['fold', 'original_fold', 'prediction_value', 'selected_epoch',
                         'checkpoint', 'checkpoint_sha256', 'selection']:
                row[name] = ''
        rows.append(row)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    target = ROOT / 'aptadb_values_with_egatrans_predictions.csv'
    with target.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='PASS', rows=len(rows), included=514, excluded=79,
        unique_raw_identity=sum(r['raw_identity_status']=='unique' for r in rows),
        ambiguous_raw_identity=sum(r['raw_identity_status']=='ambiguous' for r in rows),
        unresolved_raw_identity=sum(r['raw_identity_status']=='unresolved' for r in rows),
        label_matches_with_tolerance=sum(r['raw_saved_label_matches_with_atol_1e10'] for r in rows),
        labels_changed=False, predictions_recomputed=False,
        note='All raw candidates retained; no arbitrary match. Legacy exact-float equality is not a biological label discrepancy.',
        sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (ROOT / 'aptadb_table_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New output directory; source tables stay read-only')
    args=parser.parse_args();ROOT=args.output.resolve();ROOT.mkdir(parents=True,exist_ok=False)
    main()
