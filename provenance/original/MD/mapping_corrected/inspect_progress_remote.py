import pathlib,json,subprocess,datetime
r=pathlib.Path('/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/postprocess/mapping_corrected')
print(datetime.datetime.utcnow().isoformat()+'Z')
print(subprocess.check_output(['bash','-lc',"squeue -j 300226,300241 -o '%.18i %.12T %.12M %.24R'"],universal_newlines=True))
for apt in range(1,6):
 for rep in range(1,4):
  d=r/'runs'/('apt%d'%apt)/('rep%02d'%rep)
  done=list(d.glob('chunks/*/*_DONE.json'));print('Apt',apt,'rep',rep,'components_done',len(done),'of18','run_complete',(d/'COMPLETE.json').exists())
for name in ['complex.mdinfo','complex_pb.mdout.0']:
 p=next(iter(r.glob('runs/apt4/rep01/chunks/*/'+name)),None)
 if p:
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-1500));print(str(p),f.read().decode(errors='replace'))
