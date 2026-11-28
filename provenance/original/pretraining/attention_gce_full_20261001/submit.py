"""Separate full-pretraining seed jobs; do not submit downstream experiments."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','train'])
    args=parser.parse_args()
    assert (ROOT/'DATA_READY').exists() and (ROOT/'manifest.json').exists()
    if args.stage=='smoke':
        work=[3]
    else:
        smoke=json.loads((ROOT/'submission_smoke.jsonl').read_text().strip())
        d=ROOT/'results/smoke_pretrain_dual_seed3'/smoke['job']
        assert (d/'DONE').exists() and (d/'checkpoint_inventory.json').exists()
        state=subprocess.check_output(['/opt/gridview/slurm/bin/sacct','-n','-X','-P','-j',smoke['job'],
                                       '--format=State,ExitCode'],text=True).strip()
        assert state=='COMPLETED|0:0',state
        work=[3,9,15]
    ledger=ROOT/('submission_'+args.stage+'.jsonl')
    with ledger.open('x') as f:
        for seed in work:
            cmd=['/opt/gridview/slurm/bin/sbatch','--parsable','--job-name=fgce_'+args.stage+'_s'+str(seed)]
            if args.stage=='smoke':cmd+=['--time=00:30:00']
            cmd+=[str(ROOT/'run.sbatch'),args.stage,str(seed)]
            job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
            assert job.isdigit()
            row=dict(stage=args.stage,seed=seed,job=job,command=cmd,dependency=None,
                     scope='full-source pretraining only')
            f.write(json.dumps(row)+'\n');f.flush()
            print(json.dumps(row),flush=True)


if __name__=='__main__':
    main()
