"""Independent jobs with frozen registry before release; never resubmit implicitly."""
import json
import subprocess

import common as c

c.guard()
assert json.loads((c.ROOT/'pre_submit_checks.json').read_text())['status']=='PASS'
assert not (c.ROOT/'submissions.json').exists(), 'Do not submit this batch twice'
(c.ROOT/'runlog').mkdir(exist_ok=True)
registry=[]


def submit(task,stage,fold=0,dependencies=None):
    script='statistics.sbatch' if stage=='statistics' else 'run.sbatch'
    cmd=['/opt/gridview/slurm/bin/sbatch','--parsable','--hold','--chdir='+str(c.ROOT),
        '--job-name=cg_%s_%s_f%s'%(task[:3],stage[:3],fold),'--kill-on-invalid-dep=yes']
    if dependencies:
        cmd+=['--dependency=afterok:'+':'.join(dependencies)]
    cmd+=[str(c.ROOT/script)]
    cmd+=[stage] if stage in ['features','smoke'] else [task,str(fold)]
    job=subprocess.check_output(cmd,universal_newlines=True).strip().split(';')[0]
    assert job.isdigit(),job
    registry.append(dict(task=task,stage=stage,fold=fold,job_id=job,dependencies=dependencies or [],command=cmd))
    c.write(c.ROOT/'submissions.json',registry)
    print('SUBMITTED_HELD',json.dumps(registry[-1]),flush=True)
    return job


features=submit('shared','features')
smoke=submit('pretraining','smoke',1,[features])
fine={t:[] for t in ['classification','regression']}
for fold in range(1,6):
    pre=submit('pretraining','train',fold,[smoke])
    for task in fine:
        fine[task].append(submit(task,'train',fold,[pre]))
for task in fine:
    submit(task,'statistics',0,fine[task])
assert len(registry)==19
subprocess.check_call(['/opt/gridview/slurm/bin/scontrol','release',','.join(j['job_id'] for j in registry)])
c.write(c.ROOT/'released.json',dict(jobs=[j['job_id'] for j in registry],status='released'))
lines=['# 本批作业登记','', '五折独立预训练5次、分类微调5次、回归微调5次。另含表征提取、GPU冒烟测试和两项统计任务。',
       '', '|任务|阶段|折|作业ID|依赖|','|---|---|---:|---|---|']
lines += ['|%s|%s|%s|%s|%s|'%(j['task'],j['stage'],j['fold'],j['job_id'],','.join(j['dependencies'])) for j in registry]
(c.ROOT/'SUBMITTED.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('RELEASED_19_JOBS',flush=True)
