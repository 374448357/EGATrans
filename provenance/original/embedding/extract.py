"""Native frozen ESM2 inference; one common feature definition for both tasks."""
import json
import os
import sys
import time

import torch
import common as c

c.guard()
assert torch.cuda.is_available() and torch.cuda.device_count()==1
sys.path.insert(0,str(c.ROOT/'source'))
import esm

config=json.loads((c.ROOT/'inputs/backbone.json').read_text())
assert c.sha(config['path'])==config['sha256']
assert c.sha(config['contact_path'])==config['contact_sha256']
out=c.ROOT/'features'
out.mkdir(exist_ok=False)
started=time.perf_counter()
model,alphabet=esm.pretrained.load_model_and_alphabet_local(config['path'])
assert model.num_layers==36 and model.embed_dim==2560
model=model.float().eval().requires_grad_(False).cuda()
converter=alphabet.get_batch_converter(config['max_residues'])
proteins=json.loads((c.ROOT/'inputs/proteins.json').read_text())
records={}
with torch.inference_mode():
    for i,(key,sequence) in enumerate(sorted(proteins.items()),1):
        _,_,tokens=converter([(key,sequence)])
        output=model(tokens.cuda(),repr_layers=[config['layer']],return_contacts=False)
        n=min(len(sequence),config['max_residues'])
        value=output['representations'][config['layer']][0,1:n+1].float().cpu().clone()
        assert value.shape==(n,config['width']) and torch.isfinite(value).all()
        path=out/(key+'.pt')
        torch.save(dict(sequence=sequence,representation=value,layer=config['layer'],
            backbone_sha256=config['sha256']),path)
        records[key]=dict(path=str(path),sha256=c.sha(path),rows=n,width=value.shape[1])
        print('FEATURE',i,len(proteins),key,n,flush=True)
        del output,tokens,value
c.write(out/'manifest.json',records)
assert c.sha(config['path'])==config['sha256']
c.finish(out,dict(status='PASS',job=os.environ['SLURM_JOB_ID'],config=config,
    sequences=len(records),seconds=time.perf_counter()-started,
    peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,torch_version=torch.__version__,
    gpu=torch.cuda.get_device_name(),frozen=True,parameters=sum(p.numel() for p in model.parameters()),
    embedding_manifest_sha256=c.sha(out/'manifest.json')))
