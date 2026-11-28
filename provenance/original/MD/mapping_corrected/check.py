"""One immediate snapshot of this run, not a background monitor."""
import json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
from deploy import run
res=run((HERE/'snapshot_remote.py').read_text(),timeout=180)
assert res.returncode==0,res.stderr.decode(errors='replace')
d=json.loads(res.stdout.decode())
(HERE/'LIVE_STATUS.json').write_text(json.dumps(d,indent=2))
states={}
for l in d.pop('accounting').splitlines():
 t=l.split()
 if len(t)>1:states[t[1]]=states.get(t[1],0)+1
d['states']=states
print(json.dumps(d,ensure_ascii=False))
