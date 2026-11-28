"""classification training with the recorded 300-epoch selection procedure."""
import json
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from interaction import utils as c
from interaction.model import backbone, transfer
from interaction.metrics import metrics
from interaction.observer import ShadowStop
from interaction.data import batch_tensors, mixed_mask
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from interaction.augmentation import augmenters
from interaction.losses import MultiLossUncertainty
from interaction.epoch import train_one_epoch

def record(out,row):
    with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    if row['epoch']==1 or row['epoch']%10==0 or row.get('triggered'):
        print('EPOCH',json.dumps(row),flush=True)

def gradients(model):
    values=[p.grad for p in model.parameters() if p.grad is not None]
    assert values and all(torch.isfinite(v).all() for v in values)
    norm=float(torch.sqrt(sum(v.square().sum() for v in values)))
    assert norm>0
    return norm

def finish(out,report):
    c.guard()
    c.write(out/'report.json',report)
    c.write(out/'result_manifest.json',{p.name:c.sha(p) for p in out.iterdir() if p.is_file()})
    (out/'DONE').touch()
    print('DONE',json.dumps(report),flush=True)
    return report

class InteractionData(Dataset):
    def __init__(self,frame,features):self.frame,self.features=frame.reset_index(drop=True),features
    def __len__(self):return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        protein=self.features.protein(row.embedding_key)
        # The frozen ESM cache can truncate long sequences; validity follows its rows.
        codes=torch.tensor([ord(x.upper())-64 for x in row.Protein_seq[:len(protein)]])
        assert len(codes)==len(protein)
        return protein,row.Sequence,codes,float(row.y)

def collate(batch):
    p,a,codes,y=zip(*batch)
    return pad_sequence(p,batch_first=True),a,pad_sequence(codes,batch_first=True),torch.tensor(y)

def downstream(task, arm, protocol, out, smoke=False, parent=None, fold=1):
    cfg = protocol[task]
    c.seed(cfg['seed'])
    model = backbone(protocol.get('diagnostic_options')).cuda()
    initialized = dict(fresh_model_sha256=c.digest_state(model.state_dict()))
    if arm != 'scratch':
        if parent is None:
            ledger = [json.loads(s) for s in (c.ROOT / 'submissions.jsonl').read_text().splitlines()]
            entry, = [r for r in ledger if r['stage'] == 'pretrain' and r['arm'] == arm]
            parent = c.ROOT / 'results' / ('pretrain_' + arm) / entry['job']
        assert (parent / 'DONE').exists()
        report = json.loads((parent / 'report.json').read_text())
        path = Path(report['selected_checkpoint'])
        assert c.sha(path) == report['checkpoint_sha256']
        initialized['transfer'] = transfer(model, path)
        initialized['pretraining_effective'] = report['selected_meets_learning_criteria']
    initialized['initialized_model_sha256'] = c.digest_state(model.state_dict())
    c.write(out / 'initialization.json', initialized)
    c.write(out / 'config.json', dict(task=task, arm=arm, protocol=protocol, smoke=smoke))
    frames = {s: pd.read_csv(c.ROOT / f'inputs/{task}_{s}_{fold}.csv', float_precision='round_trip') for s in ('train', 'test')}
    smoke_reference = pd.concat([frames['train'][frames['train'].y == label].head(4) for label in (0, 1)])
    features = c.Features()
    epochs = 2 if smoke else cfg['epochs']
    lr = protocol['downstream_lr']
    frame = frames['train']
    if smoke:
        frame = frame.iloc[np.argsort(-frame.Protein_seq.str.len().to_numpy())[:32]]
    counts = frame.y.value_counts().to_dict()
    sampler = WeightedRandomSampler(torch.tensor([1 / counts[y] for y in frame.y], dtype=torch.double), len(frame), replacement=True)
    loader = DataLoader(InteractionData(frame, features), batch_size=cfg['batch_size'], sampler=sampler, collate_fn=collate, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    scheduler = c.scheduler(optimizer, cfg['epochs'] * math.ceil(len(frames['train']) / cfg['batch_size']), lr, cfg['warmup'])
    augs = augmenters(entropy_mode='probabilistic', num_mutations=3)
    balancer = MultiLossUncertainty(num_losses=5).cuda().requires_grad_(False)
    c.seed(cfg['seed'])
    rules = {'test_selected': ShadowStop('max', min_delta=0.0), 'train_loss': ShadowStop('min', min_delta=protocol['observers']['loss_min_delta'])}
    global_best = {k: None for k in rules}
    started = time.perf_counter()

    def evaluate(frame):
        model.eval()
        raw = []
        with torch.inference_mode():
            for start in range(0, len(frame), cfg['evaluation_batch']):
                p, a, amask, pmask = batch_tensors(features, frame.iloc[start:start + cfg['evaluation_batch']])
                pred, _, _ = model(a, p, apta_padding_mask=amask, protein_padding_mask=pmask)
                raw.extend(pred.flatten().cpu().tolist())
        raw = np.asarray(raw)
        y = frame.y.to_numpy()
        score = torch.sigmoid(torch.tensor(raw)).numpy()
        clean_loss = float(np.mean(np.logaddexp(0, raw) - y * raw))
        return (dict(loss=clean_loss, metrics=metrics(task, y, score), prediction_std=float(score.std())), score)
    for epoch in range(1, epochs + 1):
        objective = train_one_epoch(SimpleNamespace(loss='BCE'), model, loader, optimizer, nn.BCEWithLogitsLoss(), scheduler, augs, torch.device('cuda'), balancer)
        grad = gradients(model)
        assert np.isfinite(objective) and all((torch.isfinite(p).all() for p in model.parameters()))
        train_eval, _ = evaluate(smoke_reference if smoke else frames['train'])
        test_eval, _ = evaluate(smoke_reference if smoke else frames['test'])
        values = {'test_selected': test_eval['metrics']['AUC'], 'train_loss': train_eval['loss']}
        triggered = []
        for name, rule in rules.items():
            event = rule.update(epoch, values[name])
            if event['improved']:
                c.save(out / f'{name}_shadow_best.pt', model, optimizer, scheduler, epoch, dict(rule=rule.state(), criterion=name, task=task, arm=arm))
            if event['triggered']:
                shutil.copy2(out / f'{name}_shadow_best.pt', out / f'{name}_at_stop_best.pt')
                c.save(out / f'{name}_trigger_epoch.pt', model, optimizer, scheduler, epoch, dict(rule=rule.state(), task=task, arm=arm))
                c.write(out / f'{name}_first_trigger.json', dict(rule=rule.state(), training_continues=True))
                triggered.append(name)
            value = values[name]
            improves = value is not None and (global_best[name] is None or (value > global_best[name]['value'] if rule.mode == 'max' else value < global_best[name]['value']))
            if improves:
                global_best[name] = dict(epoch=epoch, value=value)
                c.save(out / f'{name}_all_epoch_best.pt', model, optimizer, scheduler, epoch, dict(task=task, arm=arm))
        row = dict(epoch=epoch, training_objective=float(objective), gradient_norm=grad, lr=optimizer.param_groups[0]['lr'], clean_train=train_eval, test_diagnostic=test_eval, smoke_train_only=smoke, observers={k: v.state() for k, v in rules.items()}, triggered=triggered, seconds=time.perf_counter() - started)
        record(out, row)
        if epoch % 10 == 0 or epoch == epochs:
            c.save(out / 'last.pt', model, optimizer, scheduler, epoch, dict(task=task, arm=arm, protocol=protocol))
    assert epoch == epochs
    exports = {}
    choices = {'final': out / 'last.pt'}
    for name, rule in rules.items():
        choices[name + '_shadow'] = out / (f'{name}_at_stop_best.pt' if rule.trigger_epoch is not None else f'{name}_shadow_best.pt')
        choices[name + '_all_epoch'] = out / f'{name}_all_epoch_best.pt'
        if rule.trigger_epoch is not None:
            choices[name + '_trigger_current'] = out / f'{name}_trigger_epoch.pt'
    for name, path in choices.items():
        state = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        frame = smoke_reference if smoke else frames['test']
        result, scores = evaluate(frame)
        output = frame.copy()
        output['prediction'] = scores
        output['predicted_label'] = (scores >= 0.5).astype(int)
        target = out / f'{name}_predictions.csv'
        output.to_csv(target, index=False, float_format='%.17g')
        exports[name] = dict(epoch=int(state['epoch']), metrics=result['metrics'], checkpoint=str(path), checkpoint_sha256=c.sha(path), predictions_sha256=c.sha(target), test_selected_bias=name.startswith('test_selected'))
    return finish(out, dict(status='PASS', task=task, arm=arm, fold=fold, smoke=smoke, epochs_completed=epoch, training_never_stopped=True, observers={k: v.state() for k, v in rules.items()}, global_best=global_best, exports=exports, outer_test_evaluated=not smoke, limitation='Test-selected rule is biased diagnostic; train-loss is not independent validation; existing outer folds previously inspected.', seconds=time.perf_counter() - started, peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2 ** 30))
