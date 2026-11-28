"""Rebuild protein embeddings; no feature tensors or foundation weights are shipped."""
import argparse
import hashlib
import json
from pathlib import Path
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
    p.add_argument('--model',type=Path,required=True,help='Local esm2_t36_3B_UR50D.pt, with contact-regression companion')
    p.add_argument('--proteins',type=Path,default=ROOT/'embedding/proteins.csv')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();cfg=read(ROOT/'embedding/config.json')
    import pandas as pd
    frame=pd.read_csv(a.proteins);assert {'embedding_key','Protein_seq'}<=set(frame.columns)
    assert frame.embedding_key.is_unique
    for r in frame.itertuples():assert hashlib.sha256(r.Protein_seq.upper().encode()).hexdigest()==r.embedding_key
    print(json.dumps(dict(config=cfg,proteins=len(frame),output=str(a.output)),indent=2))
    if a.dry_run:return
    import torch,esm
    assert sha(a.model)==cfg['model_sha256']
    companion=a.model.with_name(a.model.stem+'-contact-regression.pt')
    assert sha(companion)==cfg['contact_sha256']
    # The hash-verified ESM checkpoint stores its configuration as a Namespace.
    # PyTorch >=2.6 defaults to weights_only=True; allow this configuration type.
    with torch.serialization.safe_globals([argparse.Namespace]):
        model,alphabet=esm.pretrained.load_model_and_alphabet_local(str(a.model))
    assert model.num_layers==36 and model.embed_dim==2560
    model=model.float().eval().requires_grad_(False).to(a.device)
    converter=alphabet.get_batch_converter(cfg['max_residues'])
    a.output.mkdir(parents=True,exist_ok=False);index={}
    with torch.inference_mode():
        for r in frame.sort_values('embedding_key').itertuples():
            key,sequence=r.embedding_key,r.Protein_seq.upper()
            _,_,tokens=converter([(key,sequence)])
            out=model(tokens.to(a.device),repr_layers=[33],return_contacts=False)
            n=min(len(sequence),cfg['max_residues'])
            value=out['representations'][33][0,1:n+1].float().cpu().clone()
            assert value.shape==(n,2560) and torch.isfinite(value).all()
            path=a.output/(key+'.pt')
            torch.save(dict(sequence=sequence,representation=value,layer=33,backbone_sha256=cfg['model_sha256']),path)
            index[key]=dict(path=path.name,sha256=sha(path),rows=n,width=2560)
            del out,tokens,value
    (a.output/'features.json').write_text(json.dumps(index,indent=2))

if __name__=='__main__':main()
