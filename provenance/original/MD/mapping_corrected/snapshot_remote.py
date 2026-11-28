"""Cheap read-only live snapshot, no watcher service."""
import pathlib,subprocess,json,datetime
r=pathlib.Path('/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/postprocess/mapping_corrected')
states=subprocess.check_output(['bash','-lc',"sacct -X -j 300226,300241 --format=JobID,State,Elapsed -n"],universal_newlines=True)
prepared=len(list(r.glob('runs/apt*/rep*/PREPARED.json')));complete=list(r.glob('runs/apt*/rep*/COMPLETE.json'))
done=list(r.glob('runs/apt*/rep*/chunks/*/*_DONE.json'))
counts={};latest=None
for name in ['complex','receptor','ligand']:
 files=list(r.glob('runs/apt*/rep*/chunks/*/'+name+'_pb.mdout.0'))
 count=0
 for p in files:
  marker=p.parent/(name+'_DONE.json')
  if marker.exists():count+=len(json.loads(marker.read_text())['energies']['VDWAALS'])
  else:
   text=p.read_text(errors='replace');count+=text.count(' BOND    =')
 counts[name]={'files_started':len(files),'frames_written':count}
failures=[]
for p in r.glob('logs/calculate_300226_*.err'):
 t=p.read_text()
 if 'Traceback' in t:failures.append((p.name,t[-1800:]))
print(json.dumps({'utc':datetime.datetime.utcnow().isoformat()+'Z','prepared':prepared,'runs_complete':len(complete),
 'component_chunks_complete':len(done),'components':counts,'failures':failures,'accounting':states}))
