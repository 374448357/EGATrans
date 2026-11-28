"""Collect existing RMSD files and verify mapping-corrected repeat energies."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tarfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent/'fig4_base_colors_20261016'
MD = ROOT.parent/'md_npt_repeats_20261104'
REMOTE = '/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/postprocess'
for name in ['inputs', 'analysis', 'output', 'qa']:
    (ROOT/name).mkdir(parents=True, exist_ok=True)
manifest = []
def snapshot(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists(): shutil.copyfile(source, target)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    manifest.append({'source': str(source), 'snapshot': str(target.relative_to(ROOT)), 'sha256': digest})
for folder in ['source_data', 'rendered']:
    for path in (PRIOR/folder).rglob('*'):
        if path.is_file(): snapshot(path, ROOT/path.relative_to(PRIOR))
for name in ['build_print_figure.py', 'build_editable.py', 'legacy_layout.py']:
    snapshot(PRIOR/name, ROOT/('approved_a.py' if name=='build_print_figure.py' else name))
for name in ['worker.py', 'README_ZH.md']:
    snapshot(MD/'postprocess'/name, ROOT/'inputs'/('dynamics_'+name))
snapshot(MD/'manifest.json', ROOT/'inputs/md_manifest.json')
archive = ROOT/'inputs/rmsd_records.tar.gz'
if not archive.exists():
    command = f"cd {REMOTE} && find results/post_npt -type f \\( -name '*rmsd*.xvg' -o -name '*rmsd*.log' -o -name 'DYNAMICS_DONE.json' \\) -print0 | tar --null -T - -czf -"
    with archive.open('wb') as f:
        subprocess.run(['ssh', '-o', 'BatchMode=yes', '4090_1', command], stdout=f, check=True, timeout=120)
dest = ROOT/'inputs/dynamics'
dest.mkdir(exist_ok=True)
with tarfile.open(archive) as tf:
    for m in tf.getmembers():
        assert m.isfile() and (dest/m.name).resolve().is_relative_to(dest.resolve())
    tf.extractall(dest)
for path in dest.rglob('*'):
    if path.is_file():
        manifest.append({'source': f'4090_1:{REMOTE}/{path.relative_to(dest).as_posix()}',
                         'snapshot': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
corrected = MD/'postprocess/mapping_corrected/download'
snapshot(corrected/'summary/binding_energy_per_repeat.csv', ROOT/'inputs/binding_energy_per_repeat.csv')
energies, dynamics = [], []
for apt in range(1,6):
    for rep in range(1,4):
        src = corrected/f'runs/apt{apt}/rep{rep:02d}'
        for name in ['per_frame_delta_full_precision.csv','PREPARED.json','COMPLETE.json']:
            snapshot(src/name, ROOT/'inputs/energy'/f'apt{apt}/rep{rep:02d}'/name)
        frame = pd.read_csv(src/'per_frame_delta_full_precision.csv')
        assert len(frame)==202
        mean = frame.TOTAL_STP.mean()
        reference = pd.read_csv(ROOT/'inputs/binding_energy_per_repeat.csv')
        row = reference[(reference.aptamer==apt)&(reference.replicate==rep)].iloc[0]
        assert np.isclose(mean,row.corrected_binding_energy,atol=1e-9)
        energies.append({'aptamer':apt,'replicate':rep,'mean_energy_kcal_mol':mean,'n_frames':202})
        run = dest/f'results/post_npt/apt{apt}/rep{rep:02d}'
        meta = json.loads((run/'DYNAMICS_DONE.json').read_text())
        assert meta['task']['kind']=='post_npt'
        for metric in ['protein_backbone_rmsd','rna_rmsd_protein_fit']:
            text = (run/(metric+'.xvg')).read_text()
            assert 'RMSD (nm)' in text
            data = np.array([[float(v) for v in line.split()] for line in text.splitlines()
                             if line.strip() and not line.startswith(('#','@'))])
            assert data.shape==(1001,2) and np.isfinite(data).all()
            np.testing.assert_allclose(data[:,0],np.linspace(0,100,1001),atol=1e-4)
            assert np.isclose(data[:,1].mean(),meta['metrics'][metric]['full']['mean'],atol=1e-9)
            for time, value in data:
                dynamics.append({'aptamer':apt,'replicate':rep,'metric':metric,'time_ns':time,'rmsd_A':value*10})
e = pd.DataFrame(energies)
e.to_csv(ROOT/'analysis/energy_replicates.csv',index=False)
summary=e.groupby('aptamer').mean_energy_kcal_mol.agg(['mean','std','count']).reset_index()
assert summary['count'].eq(3).all()
summary['rank']=summary['mean'].rank().astype(int)
summary.to_csv(ROOT/'analysis/energy_summary.csv',index=False)
d = pd.DataFrame(dynamics)
d.to_csv(ROOT/'analysis/rmsd_all_frames.csv',index=False)
d.groupby(['metric','aptamer','replicate']).rmsd_A.agg(['mean','min','max']).to_csv(ROOT/'analysis/rmsd_run_summary.csv')
(ROOT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(summary.to_string(index=False))
print(d.groupby('metric').rmsd_A.agg(['min','max']))
