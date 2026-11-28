# Function bodies extracted verbatim from the recorded research sources.
import json, math, time
from types import SimpleNamespace
import numpy as np
import torch
import common as c
from model import EnergyModel
from pretrain_data.resident import step
from pretrain_data.losses import weighted_error_sum

def setup(cfg,n):
    c.seed(cfg['seed'])
    model=EnergyModel('dual').cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=c.scheduler(optimizer,cfg['epochs']*math.ceil(n/cfg['effective_batch']),cfg['lr'],cfg['warmup'])
    c.seed(cfg['seed'])
    return model,optimizer,scheduler
base=SimpleNamespace(setup=setup,step=step,weighted_error_sum=weighted_error_sum)
manage=SimpleNamespace(guard=lambda: c.guard())

def evaluate(model, inputs, frames, cfg, out, epoch):
    result = {}
    model.eval()
    offset = 0
    with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
        for split, frame in frames.items():
            scores = {h: [] for h in ('delta', 'E')}
            for begin in range(0, len(frame), cfg['microbatch']):
                p, a, _, _ = inputs.batch(range(offset + begin, offset + min(begin + cfg['microbatch'], len(frame))))
                pred = model(p, a)
                for h in scores:
                    scores[h].extend(pred[h].cpu().tolist())
            result[split] = {h: c.measure(frame['y_' + h], scores[h]) for h in scores}
            table = frame.copy()
            for h in scores:
                error = np.square(np.asarray(scores[h]) - frame['y_' + h].to_numpy())
                transformed = np.expm1(cfg['q'] * np.log1p(error)) / cfg['q']
                result[split][h]['weighted_generalized_error'] = float(np.mean(frame.weight.to_numpy() * transformed))
                result[split][h]['weighted_MSE'] = float(np.mean(frame.weight.to_numpy() * error))
                table['prediction_' + h] = scores[h]
            table.to_csv(out / f'evaluation_{split}_{epoch:04d}.csv', index=False, float_format='%.17g')
            offset += len(frame)
    return result

def train(protocol, frames, features, inputs, out, verification):
    cfg = protocol['pretraining']
    n = len(frames['train'])
    assert n == 270681 and len(frames['validation']) == 67100
    assert cfg['epochs'] == 300 and cfg['warmup'] == .1
    control, _, _ = base.setup(dict(cfg, lr=1e-4), n)
    initial_control = c.digest_state(control.state_dict())
    del control
    model, optimizer, scheduler = base.setup(cfg, n)
    initial = c.digest_state(model.state_dict())
    assert initial == initial_control == verification['initial_hash']
    steps = math.ceil(n / cfg['effective_batch'])
    c.write(out / 'initialization.json', dict(seed=15, initial_model_sha256=initial,
            baseline_lr_initial_model_sha256=initial_control, identical_initialization=True,
            initial_scheduler_step=scheduler.last_epoch, initial_lr=optimizer.param_groups[0]['lr'],
            peak_lr=cfg['lr'], optimizer='AdamW', scheduler_budget_epochs=300,
            warmup_epochs=30, steps_per_epoch=steps, total_scheduler_steps=300*steps,
            warmup_steps=30*steps, stop_after_epoch=20, fresh_not_resumed=True,
            training_rows=n, validation_rows=len(frames['validation'])))
    c.write(out / 'config.json', protocol)
    meta = dict(protocol=protocol, seed=15, mode='dual', q=cfg['q'],
                loss_definition=cfg['loss'], initial_model_sha256=initial)
    best = float('inf')
    for epoch in range(1, protocol['execution']['stop_after_epoch'] + 1):
        model.train()
        order = torch.randperm(n).tolist()
        totals = torch.zeros(5, dtype=torch.float64, device='cuda')
        maximum = torch.zeros((), device='cuda')
        torch.cuda.synchronize()
        started = time.perf_counter()
        for begin in range(0, n, cfg['effective_batch']):
            group = order[begin:begin + cfg['effective_batch']]
            values, norm = base.step(model, inputs, group, optimizer, scheduler, cfg,
                                    base.weighted_error_sum, fast_checks=True)
            totals += values
            maximum = torch.maximum(maximum, norm)
            update = begin // cfg['effective_batch'] + 1
            if epoch == 1 and update == 1:
                c.write(out / 'first_update.json', dict(loss=float(values[0])/len(group),
                    head_values=values.cpu().tolist(), gradient_norm=float(norm),
                    model_changed=c.digest_state(model.state_dict()) != initial,
                    scheduler_step=scheduler.last_epoch, lr=optimizer.param_groups[0]['lr']))
            if update % 2000 == 0:
                torch.cuda.synchronize()
                print('PROGRESS', dict(epoch=epoch, updates=update, seconds=time.perf_counter()-started), flush=True)
        torch.cuda.synchronize()
        values = (totals / n).cpu().tolist()
        assert np.isfinite(values).all() and scheduler.last_epoch == epoch * steps
        row = dict(epoch=epoch, training_rows=n, training_seconds=time.perf_counter()-started,
                   train_loss=values[0], gradient_norm=float(maximum), lr=optimizer.param_groups[0]['lr'],
                   scheduler_step=scheduler.last_epoch, evaluation_seconds=0.,
                   head_objectives=dict(delta=dict(weighted_generalized_error=values[1], weighted_MSE=values[2]),
                                        E=dict(weighted_generalized_error=values[3], weighted_MSE=values[4])))
        healthy = None
        if epoch % cfg['evaluate_every'] == 0:
            started = time.perf_counter()
            row['evaluation'] = evaluate(model, inputs, frames, cfg, out, epoch)
            row['evaluation_seconds'] = time.perf_counter() - started
            healthy = c.healthy(row['evaluation'])
            score = float(np.mean([row['evaluation']['validation'][h]['RMSE']**2 for h in ('delta', 'E')]))
            if score < best:
                best = score
                c.save(out / 'selected_checkpoint.pt', model, optimizer, scheduler, epoch, meta)
                c.write(out / 'selection.json', dict(epoch=epoch, full_validation_mse=score,
                         limitation='Descriptive pretraining selection, not the fixed-stage transfer plan'))
        started = time.perf_counter()
        checkpoint = out / f'epoch_{epoch:04d}.pt'
        c.save(checkpoint, model, optimizer, scheduler, epoch, meta)
        row.update(checkpoint=str(checkpoint), checkpoint_sha256=c.sha(checkpoint),
                   checkpoint_seconds=time.perf_counter()-started)
        with (out / 'history.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        c.write(out / f'ready_{epoch:04d}.json', dict(epoch=epoch, seed=15,
                  checkpoint=str(checkpoint), checkpoint_sha256=row['checkpoint_sha256'],
                  learning_criteria=healthy, evaluation_available=healthy is not None))
        print('EPOCH', json.dumps(row), flush=True)
    manage.guard()
    c.write(out / 'report.json', dict(status='PASS', completed_epoch=epoch, scheduler_budget_epochs=300,
              checkpoints_saved=20, final_checkpoint=str(checkpoint), final_sha256=row['checkpoint_sha256'],
              stop_reason='requested_epoch20_budget', limitation='Execution complete, not proof of positive transfer'))
    (out / 'DONE').touch()
