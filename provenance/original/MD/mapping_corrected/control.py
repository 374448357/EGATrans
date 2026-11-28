"""Deploy versioned correction scripts and inspect their Slurm jobs."""
import base64,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
from deploy import run,REMOTE
ROOT=REMOTE+'/postprocess/mapping_corrected'
mode=sys.argv[1]
if mode=='upload':
    paths=[p for p in HERE.iterdir() if p.suffix in ['.py','.sbatch'] and p.name!='control.py']+list(HERE.glob('*.md'))+list(HERE.glob('docs/*.md'))
    data={str(p.relative_to(HERE)).replace('\\','/'):base64.b64encode(p.read_bytes()).decode() for p in paths}
    code="""import pathlib,base64,json,subprocess
r=pathlib.Path(%r);r.mkdir(exist_ok=True);(r/'logs').mkdir(exist_ok=True)
for name,blob in json.loads(%r).items():
 p=r/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(base64.b64decode(blob))
for p in r.glob('*.sbatch'):subprocess.check_call(['bash','-n',str(p)])
print('uploaded',len(json.loads(%r)))
"""%(ROOT,json.dumps(data),json.dumps(data))
elif mode in ['submit','resubmit']:
    script=sys.argv[2];assert script in ['prepare','pilot','calculate','collect']
    dependency=sys.argv[3] if len(sys.argv)>3 else None
    code="""import pathlib,subprocess,json,datetime
r=pathlib.Path(%r);record=r/(%r+'_submission.json')
if record.exists():
 assert %r=='resubmit','Already submitted'
 old=json.loads(record.read_text())
 active=subprocess.check_output(['bash','-lc','squeue -h -j '+old['job_id']],universal_newlines=True)
 assert not active.strip(),'Previous submission still active'
 record.rename(r/(record.stem+'_'+old['job_id']+'.json'))
cmd='cd '+str(r)+' && sbatch --parsable '+%r+' '+%r+'.sbatch'
p=subprocess.run(['bash','-lc',cmd],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
assert p.returncode==0,p.stderr
data={'job_id':p.stdout.strip().split(';')[0],'command':cmd,'utc':datetime.datetime.utcnow().isoformat()+'Z'}
record.write_text(json.dumps(data,indent=2));print(json.dumps(data))
"""%(ROOT,script,mode,('--dependency=afterok:'+dependency if dependency else ''),script)
elif mode=='status':
    code="""import pathlib,json,subprocess
r=pathlib.Path(%r)
records={p.stem:json.loads(p.read_text()) for p in r.glob('*_submission.json')};print(json.dumps(records))
ids=','.join(v['job_id'] for k,v in records.items() if k!='prepare_submission')
if ids:print(subprocess.check_output(['bash','-lc',"sacct -X -j "+ids+" --format=JobID,State,Elapsed,ExitCode -n"],universal_newlines=True))
print('prepared',len(list(r.glob('runs/apt*/rep*/PREPARED.json'))),'complete',len(list(r.glob('runs/apt*/rep*/COMPLETE.json'))))
print('component_chunks_done',len(list(r.glob('runs/apt*/rep*/chunks/*/*_DONE.json'))),'delta_chunks_done',len(list(r.glob('runs/apt*/rep*/chunks/*/DELTA.json'))))
for p in r.glob('logs/*.err'):
 t=p.read_text()
 if 'Traceback' in t and any(v['job_id'] in p.name for v in records.values()):print(p.name,t[-1800:])
pilot=r/'pilot/PASSED.json'
if pilot.exists():
 t=json.loads(pilot.read_text());print('pilot',json.dumps({k:t[k] for k in ['time_ns','max_original_reproduction_error_kcal_mol','corrected_single_frame']}))
"""%ROOT
elif mode=='fetch':
    code="""import pathlib,base64,json
r=pathlib.Path(%r);files=[]
for pattern in ['*_submission*.json','summary/*','pilot/PASSED.json','runs/apt*/rep*/PREPARED.json','runs/apt*/rep*/COMPLETE.json','runs/apt*/rep*/atom_mapping.csv','runs/apt*/rep*/per_frame_delta_full_precision.csv']:
 files.extend(r.glob(pattern))
print('FILES '+json.dumps({str(p.relative_to(r)):base64.b64encode(p.read_bytes()).decode() for p in files if p.is_file()}))
"""%ROOT
else:raise SystemExit(mode)
res=run(code,timeout=180)
for line in res.stdout.decode('utf-8',errors='replace').splitlines():
    if line.startswith('FILES '):
        files=json.loads(line[6:])
        for name,blob in files.items():
            p=HERE/'download'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(base64.b64decode(blob))
        print('Fetched',len(files),'files')
    else:print(line)
print(res.stderr.decode('utf-8',errors='replace'))
assert res.returncode==0
