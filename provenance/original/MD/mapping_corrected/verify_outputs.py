"""Independent verification of downloaded frames, repeat statistics and ranking."""
import csv,json,math,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=HERE/'download'
s=json.loads((p/'summary/SUMMARY.json').read_text())
assert s['complete_runs']==15 and s['original_inputs_and_coordinates_preserved_sha256']
reports=list(p.glob('runs/*/*/COMPLETE.json'));assert len(reports)==15
errors=[];values={}
for file in reports:
    d=json.loads(file.read_text());rows=list(csv.DictReader((file.parent/'per_frame_delta_full_precision.csv').open()))
    assert len(rows)==202
    assert [int(r['frame']) for r in rows]==list(range(800,1002))
    assert max(abs(float(r['time_ns'])-(79.9+i*.1)) for i,r in enumerate(rows))<1e-10
    e=[float(r['TOTAL_STP']) for r in rows];assert all(math.isfinite(x) for x in e)
    for r in rows:
        assert abs(float(r['TOTAL_STP'])-sum(float(r[k]) for k in ['VDWAALS','EEL','EPB','ENPOLAR','EDISPER']))<1e-9
    errors.append(abs(statistics.mean(e)-d['statistics']['TOTAL_STP']['mean']))
    assert abs(statistics.stdev(e)-d['statistics']['TOTAL_STP']['sample_sd'])<1e-10
    values[(d['task']['aptamer'],d['task']['replicate'])]=statistics.mean(e)
for r in s['ranking_by_mean_energy']:
    e=[values[(r['aptamer'],i)] for i in range(1,4)]
    assert abs(statistics.mean(e)-r['mean'])<1e-10
    assert abs(statistics.stdev(e)-r['sample_sd_across_repeats'])<1e-10
assert max(errors)<1e-10
check={'verified_runs':15,'verified_frames':3030,'finite_energies':True,'all_energy_sums_match':True,
       'independent_frame_and_repeat_statistics_match':True,'max_mean_recomputation_error':max(errors),
       'original_inputs_and_coordinates_preserved_sha256':True,
       'original_reference_available_runs':sum(r['original_binding_energy'] is not None for r in s['per_repeat']),
       'max_abs_mean_internal_residual':max(abs(r['INTERNAL_RESIDUAL']) for r in s['per_repeat'])}
(p/'summary/VERIFICATION.json').write_text(json.dumps(check,indent=2))
print(json.dumps(check,indent=2))
print('APT4',[(r['replicate'],r['original_binding_energy'],r['original_frame_sd'],r['corrected_binding_energy'],r['corrected_frame_sd']) for r in s['per_repeat'] if r['aptamer']==4])
