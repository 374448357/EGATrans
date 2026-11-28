"""Verify direct sander rerun reproduces an original anomalous frame."""
import csv,json
import numpy as np
import parmed as pmd
from prepare import ROOT,POST,readcrd
from calculate import evaluate

t=json.loads((POST/'plan.json').read_text())['tasks'][3]
old=__import__('pathlib').Path(t['output_dir'])/'mmpbsa'
fixed=ROOT/'runs/apt4/rep01'
assert (fixed/'PREPARED.json').exists()
frame=96 # 89.5 ns, largest original total-energy spike
assert abs(79.9+frame*.1-89.5)<1e-8
n={k:pmd.load_file(str(old/(v+'.prmtop'))).ptr('natom') for k,v in [('complex','COM'),('receptor','REC'),('ligand','LIG')]}
coords={k:readcrd(old/('_GMXMMPBSA_'+k+'.mdcrd.0'),v)[frame:frame+1] for k,v in n.items()}
original=evaluate(ROOT/'pilot/original',old,coords)
saved=list(csv.DictReader((old/'per_frame_delta_full_precision.csv').open()))[frame]
errors={k:abs(float(saved[k])-original[k][0]) for k in original}
assert max(errors.values())<.02,errors
corrected=evaluate(ROOT/'pilot/corrected',fixed,{k:readcrd(fixed/(k+'.mdcrd'),v)[frame:frame+1] for k,v in n.items()})
report={'frame':896,'time_ns':89.5,'original_saved':saved,'original_recomputed':original,
  'max_original_reproduction_error_kcal_mol':max(errors.values()),'corrected_single_frame':corrected,
  'note':'One-frame validation only; candidate means require all 202 frames and all three repeats.'}
(ROOT/'pilot/PASSED.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
