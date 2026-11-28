import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'attention_gce_cached_20261002'
sys.path.insert(0,str(SOURCE))
import common as c


if __name__=='__main__':
    assert not (ROOT/'manifest.json').exists()
    c.guard()
    protocol=copy.deepcopy(json.loads((SOURCE/'protocol.json').read_text()))
    protocol.update(experiment=ROOT.name,run_epochs=1,source_experiment=str(SOURCE),
        pilot_scope='Input/update verification, same-GPU two-order timing, CPU/CUDA profiling, one epoch if speedup>=10%',
        checkpoint_policy='Save fixed epoch1; no best-epoch or test-based selection',archive_epochs=[1])
    protocol['pretraining']['selection']='Fixed pilot epoch1, no early stopping; subset validation for diagnostics only'
    c.write(ROOT/'protocol.json',protocol)
    for name in ['logs','results']:(ROOT/name).mkdir(exist_ok=True)
    manifest=dict(json.loads((SOURCE/'manifest.json').read_text()))
    for name in ['verify_speed.py','runner.py','train.py','common.py']:
        manifest[str(SOURCE/name)]=c.sha(SOURCE/name)
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.sbatch','.md']:manifest[str(p)]=c.sha(p)
    c.write(ROOT/'manifest.json',manifest)
    print('PREPARED',ROOT)
