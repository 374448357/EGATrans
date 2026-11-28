"""Explicit training entry; never invoked by prediction or figure commands."""
import argparse
import json
from pathlib import Path
import shutil
import torch
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interaction.utils import MODULE_ROOT as ROOT, read, sha, verify_assets
from interaction.data import Features

def main():
    task = 'classification'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--features',type=Path,required=True)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--pretrained',type=Path,help='Task-specific pinned reference checkpoint (classification pre50; regression pre10); omit both pretraining options for scratch')
    source.add_argument('--pretraining-run',type=Path,help='Output directory of pretrain_data/run.py; use its complete epoch10')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();verify_assets()
    protocol=read(ROOT/'configs/downstream.json')
    protocol['fold']=a.fold+1;protocol['study_fold']=a.fold+1
    protocol['primary_selection']='maximum_test_AUC' if task=='classification' else 'minimum_test_RMSE'
    print(json.dumps(dict(task=task,fold=a.fold,epochs=300,features=str(a.features),
                         pretrained=str(a.pretrained),pretraining_run=str(a.pretraining_run),
                         output=str(a.output),protocol=protocol[task]),indent=2))
    if a.dry_run:return
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one allocated CUDA GPU')
    if torch.cuda.mem_get_info()[0]<20*2**30:raise RuntimeError('At least 20 GiB free required by the original workflow')
    # Verify before creating anything; never silently substitute another pretraining weight.
    if a.pretrained:
        profile=read(ROOT/'configs/pretraining_profile.json')
        assert sha(a.pretrained)==profile['sha256'],f"Expected {profile['profile']}"
        protocol['diagnostic_options']=profile['model_options']
        protocol['source_profile']=profile['profile']
        protocol['current_weight']=str(a.pretrained)
    elif a.pretraining_run:
        run=a.pretraining_run.resolve()
        expected=read(ROOT/'configs/pretraining.json')
        actual=read(run/'config.json')
        for key in ['pretraining','execution']:
            assert actual[key]==expected[key],f'Pretraining recipe mismatch: {key}'
        ready=read(run/'ready_0010.json')
        history=[json.loads(line) for line in (run/'history.jsonl').read_text().splitlines() if line.strip()]
        row,=[r for r in history if r['epoch']==10]
        a.pretrained=run/'epoch_0010.pt'
        assert ready['epoch']==10 and ready['seed']==15 and ready['evaluation_available']
        assert 'evaluation' in row and row['training_rows']==270681
        assert sha(a.pretrained)==ready['checkpoint_sha256']==row['checkpoint_sha256']
        protocol['current_weight']=str(a.pretrained)
        protocol['source_profile']='New execution of the released recipe; not a historical paper checkpoint'
    protocol['arms']=['dual' if a.pretrained else 'scratch']
    if not a.pretrained:
        protocol['current_weight']=None
        protocol['transfer']='None; interaction network initialized from scratch; ESM features retained'
    from interaction import utils as c
    from interaction.training import downstream
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    workspace=a.output/'workspace';workspace.mkdir();(workspace/'inputs').mkdir()
    for split in ['train','test']:
        name=f'{task}_{split}_{a.fold+1}.csv'
        shutil.copy2(ROOT/'data/splits'/name,workspace/'inputs'/name)
    c.ROOT=workspace;c.guard=verify_assets
    c.Features=lambda:Features(a.features,'cuda')
    parent=None
    if a.pretrained:
        parent=workspace/'parent';parent.mkdir()
        c.write(parent/'report.json',dict(selected_checkpoint=str(a.pretrained.resolve()),
                checkpoint_sha256=sha(a.pretrained),selected_meets_learning_criteria=None,
                explanation='Task-specific pretraining stage; this does not assert effective transfer'))
        (parent/'DONE').touch()
    torch.set_num_threads(4)
    downstream(task,'dual' if a.pretrained else 'scratch',protocol,a.output,parent=parent,fold=a.fold+1)


if __name__ == "__main__":
    main()
