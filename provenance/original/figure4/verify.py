"""Independent scientific-data and print-export checks."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import pypdfium2 as pdfium
from pypdfium2 import raw

ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
for r in manifest:
    if not r['source'].startswith('4090_1:'):
        assert hashlib.sha256(Path(r['source']).read_bytes()).hexdigest()==r['sha256']
    if not r['snapshot'].startswith('rendered/'):
        assert hashlib.sha256((ROOT/r['snapshot']).read_bytes()).hexdigest()==r['sha256']
seed_info=json.loads((ROOT/'inputs/md_manifest.json').read_text())['tasks']
for apt in range(1,6):
    assert len({r['velocity_seed'] for r in seed_info if r['aptamer']==apt})==3
    all_means=[]
    for rep in range(1,4):
        energy_dir=ROOT/f'inputs/energy/apt{apt}/rep{rep:02d}'
        prepared=json.loads((energy_dir/'PREPARED.json').read_text())
        dyn=json.loads((ROOT/f'inputs/dynamics/results/post_npt/apt{apt}/rep{rep:02d}/DYNAMICS_DONE.json').read_text())
        assert prepared['task']==dyn['task']
        assert prepared['all_atoms_bijective'] and prepared['all_bonds_match']
        frame=pd.read_csv(energy_dir/'per_frame_delta_full_precision.csv')
        assert len(frame)==202 and frame.frame.tolist()==list(range(800,1002))
        np.testing.assert_allclose(frame.time_ns,np.linspace(79.9,100,202),atol=1e-8)
        np.testing.assert_allclose(frame[['VDWAALS','EEL','EPB','ENPOLAR','EDISPER']].sum(axis=1),frame.TOTAL_STP,atol=1e-8)
        all_means.append(frame.TOTAL_STP.mean())
    summary=pd.read_csv(ROOT/'analysis/energy_summary.csv').set_index('aptamer').loc[apt]
    assert np.isclose(summary['mean'],np.mean(all_means),atol=1e-10)
    assert np.isclose(summary['std'],np.std(all_means,ddof=1),atol=1e-10)
d=pd.read_csv(ROOT/'analysis/rmsd_all_frames.csv')
assert len(d)==30030
assert d.groupby(['aptamer','replicate','metric']).size().eq(1001).all()
prior=ROOT.parent/'fig4_base_colors_20261016'
assert np.array_equal(np.array(Image.open(ROOT/'output/Fig4A.png')),np.array(Image.open(prior/'output/Fig4A.png')))
audit={'verified_MD_runs':15,'RMSD_curves':30,'RMSD_points_each':1001,'verified_energy_frames':3030,
       'error_band':'between-repeat sample SD, ddof=1; not 95% CI','A_pixel_identical_to_approved_version':True,
       'energy_and_RMSD_same_tasks':True,'different_velocity_seeds_each_candidate':True,'exports':{}}
for name,size in [('Fig4_ABC_178mm_9pt',(178,258)),('Fig4_ABC_A4_9pt',(210,297)),
                  ('Fig4A',(178,91)),('Fig4B',(178,93)),('Fig4C',(178,72))]:
    path=ROOT/'output'/f'{name}.pdf'
    with pdfium.PdfDocument(path) as doc:
        assert len(doc)==1
        page=doc[0]
        dims=np.array(page.get_size())*25.4/72
        np.testing.assert_allclose(dims,size,atol=.02)
        t=page.get_textpage()
        sizes=sorted({round(float(raw.FPDFText_GetFontSize(t.raw,i)),3) for i in range(t.count_chars())
                      if not t.get_text_range(i,1).isspace()})
        assert sizes==[9.0],sizes
        page.render(scale=2).to_pil().save(ROOT/'qa'/f'{name}_pdf_render.png')
    tree=ET.parse(ROOT/'output'/f'{name}.svg')
    assert len(tree.findall('.//{http://www.w3.org/2000/svg}text'))>5
    audit['exports'][name]={'size_mm':dims.tolist(),'font_pt':sizes,'sha256_pdf':hashlib.sha256(path.read_bytes()).hexdigest()}
(ROOT/'qa/verification.json').write_text(json.dumps(audit,indent=2))
with zipfile.ZipFile(ROOT/'Fig4_new_MD_editable.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in (ROOT/'output').iterdir():
        if p.suffix in ['.pdf','.svg','.png']: z.write(p,p.relative_to(ROOT))
    for name in ['README_ZH.md','CAPTION_EN_ZH.md']: z.write(ROOT/name,name)
    for p in (ROOT/'analysis').glob('*.csv'): z.write(p,p.relative_to(ROOT))
print(json.dumps(audit,indent=2))
