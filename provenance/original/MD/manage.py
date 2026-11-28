"""Read-only verification/status and per-run result manifests (no retraining)."""
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def task(task_id):
    return json.loads((ROOT / 'manifest.json').read_text())['tasks'][int(task_id) - 1]


def verify(t):
    run = Path(t['run_dir'])
    for name, expected in t['mdp_sha256'].items():
        assert sha(run / 'mdp' / name) == expected, name
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for source in manifest['sources']:
        if source['aptamer'] == t['aptamer']:
            for f in source['files']:
                assert sha(Path(f['copy'])) == f['sha256'], f['copy']
    assert sha(run / 'mdp/md.mdp') == manifest['original_md_sha256']


def xvg(path):
    labels, rows = {}, []
    for line in path.read_text().splitlines():
        m = re.search(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', line)
        if m:
            labels[int(m.group(1))] = m.group(2)
        if line and not line.startswith(('#', '@')):
            values = [float(x) for x in line.split()]
            assert all(math.isfinite(x) for x in values)
            rows.append(values)
    result = {'frames': len(rows), 'time_ps': [rows[0][0], rows[-1][0]], 'statistics': {}}
    for index, name in labels.items():
        values = [r[index + 1] for r in rows]
        half = values[len(values) // 2:]
        blocks = [values[len(values) * i // 4:len(values) * (i + 1) // 4] for i in range(4)]
        result['statistics'][name] = {'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values), 'last_half_mean': statistics.mean(half),
            'quarter_means': [statistics.mean(b) for b in blocks]}
    return result


def finish(t):
    verify(t)
    run = Path(t['run_dir'])
    for phase, count in [('nvt', '500000'), ('npt', '2000000'), ('md', '50000000')]:
        text = (run / phase / (phase + '.log')).read_text()
        assert 'Finished mdrun' in text
        assert re.search(r'nsteps\s*=\s*' + count + r'\b', text)
        assert not re.search(r'LINCS WARNING|Constraint error|Fatal error', text, re.I)
    result = {'task': t, 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'npt': xvg(run / 'analysis/npt_thermodynamics.xvg'),
              'production': xvg(run / 'analysis/md_thermodynamics.xvg'),
              'equilibration_note': 'Time-series diagnostics retained; convergence requires scientific review.',
              'retained_files': []}
    for phase in ['nvt', 'npt', 'md']:
        for p in sorted((run / phase).iterdir()):
            if p.is_file():
                result['retained_files'].append({'path': str(p), 'bytes': p.stat().st_size})
    for name in ['md/md.xtc', 'md/md.tpr', 'md/md.cpt', 'md/md.gro', 'md/md.edr']:
        p = run / name
        assert p.stat().st_size > 0
    result['production_ns'] = 100
    (run / 'DONE.json').write_text(json.dumps(result, indent=2))


def status():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    rows = []
    for t in manifest['tasks']:
        run = Path(t['run_dir'])
        state = (run / 'STATUS.txt').read_text().strip() if (run / 'STATUS.txt').exists() else 'NOT_STARTED'
        rows.append(dict(t, status=state, completed=(run / 'DONE.json').exists()))
    result = {'runs': rows, 'completed': sum(x['completed'] for x in rows), 'total': len(rows)}
    for command in [['squeue', '-u', 'yangxing', '-o', '%.24i %.16P %.25j %.10T %.10M %R'],
                    ['sacct', '-X', '-j', json.loads((ROOT / 'submissions.json').read_text())['array_job_id'],
                     '-n', '-P', '--format=JobID,State,ExitCode,Elapsed,NodeList']]:
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        result[command[0]] = process.stdout.decode()
    (ROOT / 'STATUS.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    operation = sys.argv[1]
    if operation == 'status':
        status()
    else:
        t = task(sys.argv[2])
        if operation == 'env':
            for key, value in {'RUN': t['run_dir'], 'INPUT': t['input_dir'],
                               'APT': t['aptamer'], 'REP': t['replicate'],
                               'SEED': t['velocity_seed']}.items():
                print('{}={}'.format(key, shlex.quote(str(value))))
        elif operation == 'verify':
            verify(t)
        elif operation == 'finish':
            finish(t)
        else:
            raise ValueError(operation)
