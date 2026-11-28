"""Recompute unchanged PB inputs on identity-corrected coordinates, in frame chunks."""
import csv,json,os,re,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import parmed as pmd
from GMXMMPBSA.amber_outputs import PBout
from prepare import ROOT,POST,readcrd,writecrd,sha

KEYS=['VDWAALS','EEL','EPB','ENPOLAR','EDISPER']
def rst(path,xyz):
    flat=xyz.ravel()
    with path.open('w') as f:
        f.write('Identity-corrected initial coordinates\n%6d\n'%len(xyz))
        for i in range(0,len(flat),6):f.write(''.join('%12.7f'%v for v in flat[i:i+6])+'\n')
def evaluate(folder,source,coords):
    folder.mkdir(parents=True,exist_ok=True)
    report={}
    for component,label,short in [('complex','COM','com'),('receptor','REC','rec'),('ligand','LIG','lig')]:
        xyz=coords[component];crd=folder/(component+'.mdcrd');writecrd(crd,xyz)
        restart=folder/(component+'.rst7');rst(restart,xyz[0])
        prefix=folder/(component+'_pb.mdout');output=Path(str(prefix)+'.0')
        cmd=['sander','-O','-i',str(source/('_GMXMMPBSA_pb_decomp_'+short+'.mdin')),
             '-p',str(source/(label+'.prmtop')),'-c',str(restart),'-y',str(crd),
             '-o',str(output),'-r',str(folder/(component+'_final.rst7')),
             '-inf',str(folder/(component+'.mdinfo'))]
        started=time.time()
        with (folder/(component+'_sander.log')).open('w') as f:
            p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        assert p.returncode==0,(component,str(output),p.returncode)
        text=output.read_text(errors='replace')
        assert not re.search(r'PB\s*bomb|(?:FATAL|ERROR):|failed to converge',text,re.I),str(output)
        obj=PBout(component,{'sander_apbs':0,'temperature':298.15,'inp':2});obj.parse_from_file(str(prefix))
        energies={k:np.asarray(obj[k]) for k in obj.data_keys}
        assert all(len(v)==len(xyz) and np.isfinite(v).all() for v in energies.values()),(component,len(xyz))
        report[component]={'seconds':time.time()-started,'energies':{k:v.tolist() for k,v in energies.items()},'mdout_sha256':sha(output)}
        (folder/(component+'_DONE.json')).write_text(json.dumps(report[component]))
    delta={k:np.array(report['complex']['energies'][k])-np.array(report['receptor']['energies'][k])-np.array(report['ligand']['energies'][k]) for k in report['complex']['energies']}
    delta['TOTAL_STP']=sum(delta[k] for k in KEYS)
    delta['INTERNAL_RESIDUAL']=sum(delta[k] for k in ['BOND','ANGLE','DIHED','1-4 VDW','1-4 EEL'])
    data={k:v.tolist() for k,v in delta.items()};(folder/'DELTA.json').write_text(json.dumps(data))
    return data
def chunk(arg):
    out,start,stop=arg;out=Path(out);folder=out/'chunks'/('%03d_%03d'%(start,stop))
    done=folder/'DELTA.json'
    if done.exists():return {'start':start,'stop':stop,'delta':json.loads(done.read_text())}
    coords={k:readcrd(out/(k+'.mdcrd'),pmd.load_file(str(out/(v+'.prmtop'))).ptr('natom'))[start:stop] for k,v in [('complex','COM'),('receptor','REC'),('ligand','LIG')]}
    data=evaluate(folder,out,coords)
    return {'start':start,'stop':stop,'delta':data}
def main(task_id):
    t=json.loads((POST/'plan.json').read_text())['tasks'][task_id-1]
    out=ROOT/'runs'/('apt%d'%t['aptamer'])/('rep%02d'%t['replicate'])
    assert (ROOT/'pilot/PASSED.json').exists(),'Pilot comparison must pass before production'
    prep=json.loads((out/'PREPARED.json').read_text())
    if (out/'COMPLETE.json').exists():return
    nworkers=int(os.environ.get('SLURM_CPUS_PER_TASK','6'));edges=np.linspace(0,202,nworkers+1,dtype=int)
    args=[(str(out),int(a),int(b)) for a,b in zip(edges[:-1],edges[1:])]
    with ProcessPoolExecutor(max_workers=nworkers) as pool:results=list(pool.map(chunk,args))
    results.sort(key=lambda x:x['start']);delta={k:np.concatenate([np.asarray(r['delta'][k]) for r in results]) for k in results[0]['delta']}
    assert all(len(v)==202 and np.isfinite(v).all() for v in delta.values())
    with (out/'per_frame_delta_full_precision.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','time_ns']+list(delta))
        for i in range(202):w.writerow([800+i,79.9+.1*i]+[float(v[i]) for v in delta.values()])
    stats={k:{'n':202,'mean':float(v.mean()),'sample_sd':float(v.std(ddof=1)),'min':float(v.min()),'max':float(v.max())} for k,v in delta.items()}
    report={'task':t,'units':'kcal/mol','frame_count':202,'window_ns':[79.9,100.0],
      'statistics':stats,'entropy_correction':False,'atom_mapping_sha256':prep['mapping_sha256'],
      'source_topology_and_PB_inputs_unchanged':True,'correction':'Full atom-identity validated coordinate reorder only',
      'raw_outputs':'chunks/*/*_pb.mdout.0','uncertainty':'Frame SD; independent-repeat SD is calculated separately'}
    (out/'COMPLETE.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main(int(sys.argv[1]))
