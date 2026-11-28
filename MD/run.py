"""Run a recorded MD replicate from its minimized system; never runs by default."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import hashlib
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apt',type=int,choices=range(1,6),required=True)
    p.add_argument('--rep',type=int,choices=range(1,4),required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resources',type=Path,required=True,
        help='External directory containing systems/apt1..5 and forcefield/; these are not in Git')
    p.add_argument('--gmx',default='gmx')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--execute',action='store_true',help='Without this flag, print commands only')
    a=p.parse_args();out=a.output.resolve()
    system=a.resources.resolve()/f'systems/apt{a.apt}'
    mdp=ROOT/f'MD/parameters/apt{a.apt}/rep{a.rep:02d}'
    commands=[]
    for phase,previous in [('nvt',None),('npt','nvt'),('md','npt')]:
        cmd=[a.gmx,'grompp','-f',str(mdp/f'{phase}.mdp'),'-c',str(system/'em.gro') if previous is None else str(out/previous/f'{previous}.gro')]
        cmd+=['-r',str(system/'em.gro')] if previous is None else ['-t',str(out/previous/f'{previous}.cpt')]
        cmd+=['-p','mole.top','-n','index.ndx','-o',str(out/phase/f'{phase}.tpr'),'-po',str(out/phase/'mdout.mdp'),'-pp',str(out/phase/'processed.top')]
        commands.append((phase,'grompp',cmd))
        commands.append((phase,'mdrun',[a.gmx,'mdrun','-deffnm',str(out/phase/phase),'-ntmpi','1','-ntomp',str(a.threads),'-pin','on','-cpt','5']))
    print(json.dumps(commands,indent=2))
    if not a.execute:return
    if a.threads<1:raise ValueError('threads must be positive')
    for rel,expected in read(ROOT/'MD/external_resources.json')['files'].items():
        if rel.startswith((f'systems/apt{a.apt}/','forcefield/')):
            f=a.resources/rel
            if not f.is_file():raise FileNotFoundError(f'External MD resource not found: {f}')
            assert sha(f)==expected,rel
    version=subprocess.check_output([a.gmx,'--version'],text=True,stderr=subprocess.STDOUT)
    if '2025.1' not in version:raise RuntimeError('Recorded runs used GROMACS 2025.1')
    out.mkdir(parents=True,exist_ok=False);work=out/'work';work.mkdir()
    for f in system.iterdir():
        if f.suffix in ['.top','.itp','.ndx']:shutil.copy2(f,work/f.name)
    shutil.copytree(a.resources/'forcefield/amber99sb-ildn.ff',work/'amber99sb-ildn.ff')
    (out/'gromacs_version.txt').write_text(version)
    for phase in ['nvt','npt','md']:(out/phase).mkdir()
    for phase,kind,cmd in commands:
        with (out/phase/f'{kind}.stdout').open('w') as stream:
            subprocess.run(cmd,cwd=work,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if kind=='mdrun':
            log=(out/phase/f'{phase}.log').read_text()
            assert 'Finished mdrun' in log
            for bad in ['LINCS WARNING','Constraint error','Fatal error','Segmentation fault']:
                assert bad.lower() not in log.lower(),bad
    (out/'DONE.json').write_text(json.dumps(dict(aptamer=a.apt,replicate=a.rep,status='completed'),indent=2))

if __name__=='__main__':main()
