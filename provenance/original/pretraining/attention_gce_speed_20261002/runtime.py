"""Device-resident immutable inputs and fewer host synchronizations."""
import time
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


class PreparedInputs:
    def __init__(self, frame, features, device='cuda', budget_gib=8):
        started=time.perf_counter()
        self.device=torch.device(device)
        keys=sorted(set(frame.embedding_key))
        sequences=sorted(set(frame.Sequence))
        proteins=[features.protein(key) for key in keys]
        tokens=[features.rna(seq) for seq in sequences]
        pmap={key:i for i,key in enumerate(keys)}
        amap={seq:i for i,seq in enumerate(sequences)}
        pi=np.array([pmap[key] for key in frame.embedding_key],dtype=np.int64)
        ai=np.array([amap[seq] for seq in frame.Sequence],dtype=np.int64)
        self.protein_lengths=np.array([len(x) for x in proteins])[pi]
        self.rna_lengths=np.array([len(x) for x in tokens])[ai]
        pmax=max(len(x) for x in proteins)
        amax=max(len(x) for x in tokens)
        estimate=len(proteins)*pmax*proteins[0].shape[1]*4+len(tokens)*amax+len(frame)*28
        assert estimate<budget_gib*2**30, 'Input table budget exceeded; no truncation is allowed'
        self.proteins=pad_sequence(proteins,batch_first=True).to(self.device)
        token_table=torch.zeros((len(tokens),amax),dtype=torch.uint8)
        for i,value in enumerate(tokens):
            token_table[i,:len(value)]=value.to(torch.uint8)
        self.tokens=token_table.to(self.device)
        self.protein_ids=torch.from_numpy(pi).to(self.device)
        self.rna_ids=torch.from_numpy(ai).to(self.device)
        self.targets=torch.tensor(frame[['y_delta','y_E']].to_numpy(),dtype=torch.float32,device=self.device)
        self.weights=torch.tensor(frame.weight.to_numpy(),dtype=torch.float32,device=self.device)
        self.info=dict(rows=len(frame),proteins=len(keys),unique_rna=len(sequences),
            max_protein_length=pmax,max_rna_length=amax,input_table_GiB=estimate/2**30,
            preparation_seconds=time.perf_counter()-started,device=str(self.device))

    def batch(self, indices):
        indices=np.asarray(indices,dtype=np.int64)
        pmax=int(self.protein_lengths[indices].max())
        amax=int(self.rna_lengths[indices].max())
        ids=torch.as_tensor(indices,device=self.device)
        p=self.proteins[:,:pmax].index_select(0,self.protein_ids[ids])
        token=self.tokens[:,:amax].index_select(0,self.rna_ids[ids]).long()
        a=torch.nn.functional.one_hot(token,num_classes=6).float()
        return p,a,self.targets[ids],self.weights[ids]


def step(model, inputs, group, optimizer, scheduler, cfg, weighted_error_sum, fast_checks=True):
    optimizer.zero_grad(set_to_none=True)
    totals=torch.zeros(5,dtype=torch.float64,device='cuda')
    objective=torch.zeros((),device='cuda')
    for offset in range(0,len(group),cfg['microbatch']):
        ids=group[offset:offset+cfg['microbatch']]
        p,a,targets,w=inputs.batch(ids)
        pred=model(p,a)
        terms=[]
        squared=[]
        for j,h in enumerate(('delta','E')):
            terms.append(weighted_error_sum(pred[h],targets[:,j],w,cfg['q']))
            squared.append((w*(pred[h]-targets[:,j]).square()).sum())
        loss=sum(terms)/2/len(group)
        if not fast_checks:
            assert torch.isfinite(loss)
            float(loss.detach())
            for term,raw in zip(terms,squared):
                float(term.detach());float(raw.detach())
        loss.backward()
        objective+=loss.detach()
        totals+=torch.stack([loss.detach().double()*len(group),terms[0].detach().double(),
            squared[0].detach().double(),terms[1].detach().double(),squared[1].detach().double()])
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    norm=torch.sqrt(sum(v.square().sum() for v in gradients))
    if not fast_checks:
        assert all(torch.isfinite(v).all() for v in gradients)
        assert float(norm)>0
    # A non-finite gradient makes the clipping norm non-finite and aborts before step.
    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
    assert torch.isfinite(objective) & torch.isfinite(norm) & (norm>0)
    optimizer.step()
    scheduler.step()
    return totals,norm.detach()
