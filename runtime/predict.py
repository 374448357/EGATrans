"""Re-inference with the entire fitted fold checkpoint, without resetting its head."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from runtime.bridge import ROOT,Features,read,sha,verify_assets

def main(task=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if task is None:parser.add_argument('--task',choices=['classification','regression'],required=True)
    parser.add_argument('--fold',type=int,choices=range(5),required=True)
    parser.add_argument('--features',type=Path,required=True)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint-dir',type=Path,
        help='Weight root containing classification/ and regression/; use checkpoints/ for the bundled reference models')
    source.add_argument('--run-dir',type=Path,help='Completed output of interaction/run.py or Affinity/run.py')
    parser.add_argument('--profile',choices=['pretrained','scratch'],default='pretrained',
        help='Reference weight map; used only with --checkpoint-dir')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args();task=task or args.task
    if args.output.exists():raise FileExistsError(args.output)
    verify_assets()
    from model import backbone
    from diagnostic_model import batch_tensors
    if args.run_dir:
        run=args.run_dir.resolve()
        assert (run/'DONE').is_file(),'Training output is not complete'
        report=read(run/'report.json');config=read(run/'config.json')
        assert report['status']=='PASS' and report['epochs_completed']==300 and not report['smoke']
        assert report['task']==config['task']==task and report['fold']==args.fold+1
        export=report['exports']['test_selected_all_epoch']
        checkpoint=run/Path(export['checkpoint']).name
        module='interaction' if task=='classification' else 'Affinity'
        item=dict(epoch=export['epoch'],sha256=export['checkpoint_sha256'],
                  test=f'{module}/data/splits/{task}_test_{args.fold+1}.csv',
                  model_options=config['protocol'].get('diagnostic_options',{}))
        assert sha(run/'workspace/inputs'/Path(item['test']).name)==sha(ROOT/item['test'])
        transform_path=run/'target_transform.json'
    else:
        name='checkpoints.json' if args.profile=='pretrained' else 'checkpoints_no_pt.json'
        item,=[r for r in read(ROOT/'configs'/name) if r['task']==task and r['fold']==args.fold]
        checkpoint=args.checkpoint_dir/item['checkpoint']
        transform_path=ROOT/item['target_transform'] if task=='regression' else None
    if not checkpoint.is_file():raise FileNotFoundError(f'External checkpoint not found: {checkpoint}')
    assert sha(checkpoint)==item['sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['epoch']==item['epoch']
    torch.set_num_threads(4)
    model_options=item.get('model_options',{'padding_mask':True})
    model=backbone(model_options).to(args.device)
    model.load_state_dict(saved['model'],strict=True);model.eval().requires_grad_(False)
    features=Features(args.features,args.device)
    frame=pd.read_csv(ROOT/item['test'],float_precision='round_trip')
    batch=32 if task=='classification' else 4
    values=[]
    with torch.inference_mode():
        for begin in range(0,len(frame),batch):
            p,a,amask,pmask=batch_tensors(features,frame.iloc[begin:begin+batch])
            pred,_,_=model(a,p,apta_padding_mask=amask,protein_padding_mask=pmask)
            values.extend(pred.flatten().cpu().tolist())
    # Original evaluation applies sigmoid after collecting float64 Python logits.
    raw=np.asarray(values);assert np.isfinite(raw).all()
    frame['fold']=args.fold
    if task=='classification':
        frame['prediction_score']=torch.sigmoid(torch.tensor(raw)).numpy()
        frame['prediction_label']=(frame.prediction_score>=.5).astype(int)
    else:
        transform=read(transform_path)
        frame['prediction_value']=raw*transform['std']+transform['mean']
    frame['selected_epoch']=item['epoch']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.output,index=False,float_format='%.17g')
    args.output.with_suffix('.audit.json').write_text(json.dumps(dict(task=task,fold=args.fold,
        rows=len(frame),model_options=model_options,checkpoint_sha256=item['sha256'],epoch=item['epoch'],device=args.device,
        feature_index_sha256=sha(args.features),torch_version=torch.__version__,training=False,
        profile='new_run' if args.run_dir else args.profile),indent=2))
    print(args.output)

if __name__=='__main__':main()
