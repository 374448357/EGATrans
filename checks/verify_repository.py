"""Verify the code/data-only Git tree. No GPU, training, inference or downloads."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.bridge import read,sha,verify_assets

FORBIDDEN={'.pt','.pth','.ckpt','.safetensors','.onnx','.bin','.npy','.npz','.pkl','.pickle',
           '.h5','.hdf5','.xtc','.trr','.tpr','.cpt','.edr','.gro','.zip','.tar','.gz'}

def main():
    verify_assets()
    # Inspect actual tracked files, so local ignored checkpoints remain allowed.
    if (ROOT/'.git').exists():
        tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
        forbidden_tracked = [p for p in tracked if p and Path(p).suffix.lower() in FORBIDDEN]
        assert not forbidden_tracked, ('Forbidden tracked payloads', forbidden_tracked)
    manifest=read(ROOT/'ASSET_MANIFEST.json')
    code=[];bad=[];too_big=[]
    for rel in manifest:
        p=ROOT/rel
        if p.suffix.lower() in FORBIDDEN:bad.append(rel)
        if p.stat().st_size>=8*2**20:too_big.append(rel)
        if p.suffix=='.py':
            ast.parse(p.read_text(encoding='utf-8-sig'),filename=rel);code.append(rel)
    assert not bad,('Forbidden weights/cache/archive files',bad)
    assert not too_big,('Unexpected large payloads',too_big)
    assert not (ROOT/'results/checkpoints').exists()
    assert not (ROOT/'MD/systems').exists()
    assert not (ROOT/'MD/forcefield').exists()
    assert not list((ROOT/'pretrain_data').glob('*.csv'))
    missing=[]
    for rel in manifest:
        f=ROOT/rel
        if f.suffix!='.md' or rel.startswith('provenance/'):continue
        for target in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
            target=target.split('#')[0]
            if not target or '://' in target or target.startswith('mailto:'):continue
            if not (f.parent/target).exists():missing.append((rel,target))
    assert not missing,('Broken documentation links',missing)
    preserved=0
    updated=0
    updates=read(ROOT/'provenance/release_updates.json')
    for name in ['remote_sources.json','local_sources.json']:
        obj=read(ROOT/'provenance'/name);rows=obj['files'] if isinstance(obj,dict) else obj
        for r in rows:
            actual=sha(ROOT/r['destination'])
            if r['destination'] in updates:
                change=updates[r['destination']]
                assert r['sha256']==change['original_sha256'],r['destination']
                assert actual==change['release_sha256'],r['destination']
                updated+=1
            else:
                assert actual==r['sha256'],r['destination']
                preserved+=1
    checkpoint_count=0
    for name in ['checkpoints.json','checkpoints_no_pt.json']:
        rows=read(ROOT/'configs'/name)
        assert len(rows)==10
        assert all(r['availability'].startswith('external') for r in rows)
        assert {r['fold'] for r in rows if r['task']=='classification'}==set(range(5))
        assert {r['fold'] for r in rows if r['task']=='regression'}==set(range(5))
        for row in rows:
            assert (ROOT/row['test']).is_file()
            if row['target_transform']:assert (ROOT/row['target_transform']).is_file()
        checkpoint_count+=len(rows)
    largest=max(manifest,key=lambda x:(ROOT/x).stat().st_size)
    result=dict(status='PASS',files=len(manifest),bytes=sum((ROOT/r).stat().st_size for r in manifest),
        python_files_parsed=len(code),byte_preserved_sources=preserved,documented_source_updates=updated,largest_file=largest,
        largest_bytes=(ROOT/largest).stat().st_size,weights_in_repository=0,embedding_tensors_in_repository=0,
        archives_in_repository=0,checkpoint_metadata_entries=checkpoint_count,broken_documentation_links=0,
        scope='Integrity, source syntax and repository payload only; not new training or inference')
    (ROOT/'checks/repository_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
