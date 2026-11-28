"""One recorded retry after all initial jobs have failed or dependency-cancelled."""
import json
from pathlib import Path
import shutil
import subprocess

import common as c

c.guard()
old=json.loads((c.ROOT/'submissions.json').read_text())
assert [int(j['job_id']) for j in old]==list(range(269978,269997))
state=subprocess.check_output(['/opt/gridview/slurm/bin/sacct','-X','-n','-P',
    '-j',','.join(j['job_id'] for j in old),'-o','JobID,State,ExitCode'],universal_newlines=True)
states={line.split('|')[0]:line.split('|')[1] for line in state.splitlines() if line.strip()}
assert states['269978']=='FAILED'
assert all(states[j['job_id']]=='CANCELLED' for j in old[1:])
archive=c.ROOT/'failed_attempt_269978'
archive.mkdir(exist_ok=False)
for name in ['submissions.json','released.json','SUBMITTED.md']:
    shutil.copy2(c.ROOT/name,archive/name)
(archive/'accounting.psv').write_text(state)
partial=c.ROOT/'features'
assert partial.resolve().parent==c.ROOT.resolve() and not (partial/'DONE').exists()
assert not list(partial.glob('*.pt')), 'Do not move a completed embedding bank'
partial.rename(archive/'features_partial')
reason=dict(failed_job='269978',reason='node17 allocated device occupied by two unrelated processes (~22.2 GiB)',
    first_operation_failed='moving ESM backbone to GPU; no sequence inference or training',
    changes='Slurm partition override only: gpu_4090D,NVIDIA_4090',
    source_code_loss_data_hyperparameters_unchanged=True,original_processes_untouched=True)
c.write(archive/'failure.json',reason)
new=[]
mapping={}
for item in old:
    stage,task,fold=item['stage'],item['task'],item['fold']
    deps=[mapping[d] for d in item['dependencies']]
    cmd=['/opt/gridview/slurm/bin/sbatch','--parsable','--hold','--chdir='+str(c.ROOT),
        '--job-name=cg2_%s_%s_f%s'%(task[:3],stage[:3],fold),'--kill-on-invalid-dep=yes']
    if stage!='statistics':
        cmd+=['--partition=gpu_4090D,NVIDIA_4090']
    if deps:
        cmd+=['--dependency=afterok:'+':'.join(deps)]
    cmd+=[str(c.ROOT/('statistics.sbatch' if stage=='statistics' else 'run.sbatch'))]
    cmd+=[stage] if stage in ['features','smoke'] else [task,str(fold)]
    job=subprocess.check_output(cmd,universal_newlines=True).strip().split(';')[0]
    assert job.isdigit()
    mapping[item['job_id']]=job
    new.append(dict(task=task,stage=stage,fold=fold,job_id=job,dependencies=deps,command=cmd,
        replaces_cancelled_or_failed_job=item['job_id']))
    c.write(c.ROOT/'submissions.json',new)
    print('RETRY_SUBMITTED_HELD',job,task,stage,fold,flush=True)
assert len(new)==19
c.guard()
subprocess.check_call(['/opt/gridview/slurm/bin/scontrol','release',','.join(j['job_id'] for j in new)])
c.write(c.ROOT/'released.json',dict(jobs=[j['job_id'] for j in new],status='released',retry=reason))
lines=['# 本批作业登记','', '初次表征提取269978因node17其他进程占满显存失败，后续依赖作业自动取消。',
    '以下为只更换GPU队列后的新登记；未改变模型、数据、损失或超参数。旧登记和失败证据保留在failed_attempt_269978。',
    '', '|任务|阶段|折|作业ID|依赖|','|---|---|---:|---|---|']
lines+=['|%s|%s|%s|%s|%s|'%(j['task'],j['stage'],j['fold'],j['job_id'],','.join(j['dependencies'])) for j in new]
(c.ROOT/'SUBMITTED.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('RETRY_RELEASED',json.dumps(mapping),flush=True)
