"""Validate every MD/AMBER atom and write reordered copies; never edit sources."""
import csv,hashlib,json,subprocess,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import parmed as pmd

ROOT=Path(__file__).resolve().parent
POST=ROOT.parent
EXP=POST.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(s):
    return {'O1P':'OP1','O2P':'OP2','OC1':'O','OC2':'OXT','H5T':"HO5'",'H3T':"HO3'",
      "H5'1":"H5'","H5'2":"H5''","H2'1":"H2'","HO'2":"HO2'"}.get(s,s.replace('*',"'"))
def rescanon(s):
    if s in ['HID','HIE','HIP','HIS']:return 'HIS'
    if s in ['CYS','CYX','CYM']:return 'CYS'
    if s in ['A','C','G','U','A3','C3','G3','U3','A5','C5','G5','U5']:return s[0]
    return s
def heavyname(name,resname):
    return 'CD1' if resname=='ILE' and name=='CD' else canon(name)
def element(m):
    return min([(1,1.008),(6,12.01),(7,14.01),(8,16.0),(15,30.97),(16,32.06)],key=lambda x:abs(x[1]-m))[0]
def native_top(p):
    definitions={};mol=None;section=None;order=[]
    for line in p.read_text().splitlines():
        l=line.split(';')[0].strip()
        if not l or l.startswith('#'):continue
        if l.startswith('['):section=l.strip('[] ').strip();continue
        t=l.split()
        if section=='moleculetype':
            mol=t[0];definitions[mol]={'atoms':[],'bonds':[]};section=None
        elif section=='atoms':
            if mol.startswith('Protein') or mol.startswith('RNA'):
                definitions[mol]['atoms'].append({'local':int(t[0])-1,'type':t[1],'resnr':int(t[2]),
                  'resname':t[3],'name':t[4],'charge':float(t[6]),'mass':float(t[7])})
            else:definitions[mol]['atoms'].append(None)
        elif section in ['bonds','constraints']:definitions[mol]['bonds'].append((int(t[0])-1,int(t[1])-1))
        elif section=='molecules':order.append((t[0],int(t[1])))
    atoms=[];bonds=[];global_offset=0;res_offset=0
    for name,count in order:
        d=definitions[name]
        for copy in range(count):
            if name.startswith('Protein') or name.startswith('RNA'):
                offset=len(atoms);residues=list(dict.fromkeys(a['resnr'] for a in d['atoms']))
                for a in d['atoms']:
                    atoms.append(dict(a,molecule=name,residue=res_offset+residues.index(a['resnr']),
                                      element=element(a['mass']),md_index_1based=global_offset+a['local']+1))
                bonds.extend((i+offset,j+offset) for i,j in d['bonds']);res_offset+=len(residues)
            global_offset+=len(d['atoms'])
    return atoms,set(tuple(sorted(x)) for x in bonds)
def readcrd(p,n):
    lines=p.read_text().splitlines()[1:]
    raw=np.array([float(l[i:i+8]) for l in lines for i in range(0,len(l),8) if l[i:i+8].strip()])
    assert raw.size==202*n*3,(str(p),raw.size,n)
    return raw.reshape(202,n,3)
def writecrd(p,xyz):
    with p.open('w') as f:
        f.write('Atom-identity reordered copy; same 202 original MD frames\n')
        for frame in xyz:
            flat=frame.ravel()
            for i in range(0,len(flat),10):f.write(''.join('%8.3f'%x for x in flat[i:i+10])+'\n')
def build_mapping(atoms,bonds,top):
    assert len(atoms)==len(top.atoms)
    nbr=defaultdict(set)
    for a,b in bonds:nbr[a].add(b);nbr[b].add(a)
    keys={};mapping={};methods={}
    for i,a in enumerate(atoms):
        if a['element']>1:
            k=(a['residue'],heavyname(a['name'],a['resname']));assert k not in keys,k;keys[k]=i
    for a in top.atoms:
        if a.atomic_number>1:
            i=keys[(a.residue.idx,heavyname(a.name,a.residue.name))]
            assert atoms[i]['element']==a.atomic_number
            assert rescanon(atoms[i]['resname'])==rescanon(a.residue.name)
            mapping[a.idx]=i;methods[a.idx]='residue+heavy_atom_identity'
    nh=defaultdict(list);ah=defaultdict(list)
    for i,a in enumerate(atoms):
        if a['element']==1:
            parents=list(nbr[i]);assert len(parents)==1 and atoms[parents[0]]['element']>1
            nh[parents[0]].append(i)
    for a in top.atoms:
        if a.atomic_number==1:
            parents=[b.idx for b in a.bond_partners];assert len(parents)==1
            ah[mapping[parents[0]]].append(a.idx)
    assert set(nh)==set(ah)
    for parent,native in nh.items():
        amber=ah[parent];assert len(native)==len(amber)
        nk={canon(atoms[i]['name']):i for i in native};ak={canon(top.atoms[j].name):j for j in amber}
        if set(nk)==set(ak) and len(nk)==len(native):
            pairs=[(ak[k],nk[k]) for k in nk];method='hydrogen_identity+bonded_parent'
        else:
            # Differently numbered H atoms on the same parent may be paired by
            # order only when their energy parameters are equivalent in BOTH FFs.
            ns={(atoms[i]['type'],atoms[i]['charge'],atoms[i]['mass']) for i in native}
            aps={(top.atoms[j].type,round(top.atoms[j].charge,6),round(top.atoms[j].mass,4)) for j in amber}
            assert len(ns)==len(aps)==1,(parent,native,amber,ns,aps)
            pairs=list(zip(sorted(amber),sorted(native)));method='equivalent_hydrogens_same_parent_order'
        for j,i in pairs:mapping[j]=i;methods[j]=method
    assert len(mapping)==len(atoms) and len(set(mapping.values()))==len(atoms)
    mapped_bonds={tuple(sorted((mapping[b.atom1.idx],mapping[b.atom2.idx]))) for b in top.bonds}
    assert mapped_bonds==bonds,('bond_graph_difference',len(mapped_bonds-bonds),len(bonds-mapped_bonds))
    for j,i in mapping.items():
        assert top.atoms[j].residue.idx==atoms[i]['residue']
        assert top.atoms[j].atomic_number==atoms[i]['element']
    return np.array([mapping[j] for j in range(len(atoms))]),methods

def main(task_id):
    t=json.loads((POST/'plan.json').read_text())['tasks'][task_id-1]
    assert t['kind']=='post_npt';old=Path(t['output_dir'])/'mmpbsa'
    out=ROOT/'runs'/('apt%d'%t['aptamer'])/('rep%02d'%t['replicate']);out.mkdir(parents=True,exist_ok=True)
    if (out/'PREPARED.json').exists():return
    nativep=Path(t['md_dir'])/'processed.top';atoms,bonds=native_top(nativep)
    tops={k:pmd.load_file(str(old/(v+'.prmtop'))) for k,v in [('complex','COM'),('receptor','REC'),('ligand','LIG')]}
    top=tops['complex'];nr=len(tops['receptor'].atoms);mapping,methods=build_mapping(atoms,bonds,top)
    groups={};group=None
    for line in (old.parent/'analysis.ndx').read_text().splitlines():
        if line.strip().startswith('['):group=line.strip().strip('[] ').strip();groups[group]=[]
        elif group:groups[group].extend(map(int,line.split()))
    assert [a['md_index_1based'] for a in atoms]==groups['Protein_RNA_analysis']
    assert len(atoms)==nr+len(tops['ligand'].atoms)
    coords={k:readcrd(old/('_GMXMMPBSA_'+k+'.mdcrd.0'),len(v.atoms)) for k,v in tops.items()}
    assert np.array_equal(coords['complex'],np.concatenate([coords['receptor'],coords['ligand']],axis=1))
    corrected=coords['complex'][:,mapping,:]
    # Native coordinates provide an independent check of stream atom ordering.
    gro=out/'native_first_frame.gro'
    p=subprocess.run(['gmx','trjconv','-s',t['md_dir']+'/md.tpr','-f',str(old.parent/'md_nopbc.xtc'),
      '-n',str(old.parent/'analysis.ndx'),'-o',str(gro),'-dump','79900','-ndec','6'],
      input='Protein_RNA_analysis\n',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True)
    (out/'native_frame_export.log').write_text(p.stdout);assert p.returncode==0
    native_xyz=np.array([[float(v)*10 for v in l[20:].split()[:3]] for l in gro.read_text().splitlines()[2:-1]])
    anchor=np.array([i for i,a in enumerate(atoms) if a['molecule'].startswith('Protein') and a['element']>1])
    x=native_xyz[anchor];y=coords['complex'][0,anchor];xc=x.mean(0);yc=y.mean(0)
    u,s,v=np.linalg.svd((x-xc).T@(y-yc));rot=u@np.diag([1,1,np.linalg.det(u@v)])@v
    aligned=(native_xyz-xc)@rot+yc
    error=np.linalg.norm(aligned-coords['complex'][0],axis=1)
    assert error.max()<.03,('native_coordinate_stream_not_index_order',error.max())
    amberrec=list(top.atoms[:nr]);amberlig=list(top.atoms[nr:])
    def sig(a):return (a.name,a.type,round(a.charge,6),round(a.mass,4),round(a.rmin,6),round(a.epsilon,6))
    assert list(map(sig,amberrec))==list(map(sig,tops['receptor'].atoms))
    assert list(map(sig,amberlig))==list(map(sig,tops['ligand'].atoms))
    origins={}
    for name in ['COM.prmtop','REC.prmtop','LIG.prmtop','mmpbsa.in']+['_GMXMMPBSA_pb_decomp_'+v+'.mdin' for v in ['com','rec','lig']]:
        p=old/name;dest=out/name;dest.write_bytes(p.read_bytes());origins[str(p)]=sha(p);assert sha(dest)==sha(p)
    for k,xyz in [('complex',corrected),('receptor',corrected[:,:nr]),('ligand',corrected[:,nr:])]:
        dest=out/(k+'.mdcrd');writecrd(dest,xyz);assert np.array_equal(readcrd(dest,len(tops[k].atoms)),xyz)
    with (out/'atom_mapping.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['amber_index_1based','native_selected_index_1based','md_index_1based','molecule','native_resnr','native_resname','native_atom','amber_resnr','amber_resname','amber_atom','element','method'])
        for j,i in enumerate(mapping):
            a=atoms[i];b=top.atoms[j];w.writerow([j+1,i+1,a['md_index_1based'],a['molecule'],a['resnr'],a['resname'],a['name'],b.residue.idx+1,b.residue.name,b.name,a['element'],methods[j]])
    changes=[{'amber_index':j+1,'native_selected_index':int(i+1),'amber_atom':top.atoms[j].name,'native_atom':atoms[i]['name']} for j,i in enumerate(mapping) if j!=i]
    report={'task':t,'atom_count':len(atoms),'bond_count':len(bonds),'all_atoms_bijective':True,'all_elements_match':True,
      'all_residues_match':True,'all_bonds_match':True,'native_frame_max_alignment_error_A':float(error.max()),
      'reordered_atoms':changes,'frame_count':202,'source_topology_sha256':sha(nativep),
      'source_file_sha256':origins,'original_complex_mdcrd_sha256':sha(old/'_GMXMMPBSA_complex.mdcrd.0'),
      'corrected_complex_mdcrd_sha256':sha(out/'complex.mdcrd'),'corrected_receptor_mdcrd_sha256':sha(out/'receptor.mdcrd'),
      'corrected_ligand_mdcrd_sha256':sha(out/'ligand.mdcrd'),'mapping_sha256':sha(out/'atom_mapping.csv')}
    (out/'PREPARED.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'task':task_id,'atoms':len(atoms),'reordered':changes,'native_max_error_A':float(error.max())}))

if __name__=='__main__':main(int(sys.argv[1]))
