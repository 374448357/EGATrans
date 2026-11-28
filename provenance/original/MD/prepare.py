"""Freeze existing EM inputs and prepare exactly 5 x 3 MD repeats; no submission."""
import hashlib
import json
import re
import shutil
from pathlib import Path

BASE = Path('/public/home/yangxing/code/NAMatch/experment/MD')
ROOT = BASE / 'npt_repeats_20261104'
SOURCES = {
    1: BASE / 'apt1_rebuild_20261023',
    2: BASE / 'thrombin/Thrombin2',
    3: BASE / 'thrombin/Thrombin6',
    4: BASE / 'thrombin/Thrombin8',
    5: BASE / 'thrombin/Thrombin_gemini',
}
FF = Path('/public/software/apps/gromacs/2025.1-gpu/share/gromacs/top/amber99sb-ildn.ff')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def params(text):
    result = {}
    for line in text.splitlines():
        line = line.split(';', 1)[0].strip()
        if '=' in line:
            k, v = line.split('=', 1)
            k = k.strip().lower().replace('_', '-')
            if k in result:
                raise ValueError('Duplicate MDP key: ' + k)
            result[k] = v.strip()
    return result


def replace(text, updates, remove=()):
    seen = set()
    out = []
    for line in text.splitlines():
        raw = line.split(';', 1)[0]
        key = raw.split('=', 1)[0].strip().lower().replace('_', '-') if '=' in raw else ''
        if key in remove:
            continue
        if key in updates:
            out.append('{:25s} = {}'.format(key, updates[key]))
            seen.add(key)
        else:
            out.append(line)
    for key, value in updates.items():
        if key not in seen:
            out.append('{:25s} = {}'.format(key, value))
    return '\n'.join(out) + '\n'


def main():
    if (ROOT / 'manifest.json').exists():
        raise RuntimeError('Manifest already exists; use the existing frozen preparation.')
    # Validate every source before copying anything.
    required = ['mole.top', 'mole_Protein_chain_A.itp', 'mole_RNA_chain_B.itp',
                'posre_Protein_chain_A.itp', 'posre_RNA_chain_B.itp', 'index.ndx']
    for source in SOURCES.values():
        assert (source / 'output/em/em.gro').is_file(), source
        for name in required:
            assert (source / 'runlog' / name).is_file(), (source, name)
    assert FF.is_dir()
    nvt = (BASE / 'mdp/nvt.mdp').read_text()
    md = (BASE / 'mdp/md.mdp').read_text()
    assert params(nvt)['nsteps'] == '500000'
    assert params(md)['nsteps'] == '50000000'
    assert params(md)['pcoupl'].lower() == 'no'
    # Added stage inherits the actual NVT forces/thermostat/constraints. No new
    # position restraints. Two ns at the unchanged 1-fs equilibration time step.
    changes = {'nsteps': '2000000', 'continuation': 'yes', 'gen-vel': 'no',
               'pcoupl': 'C-rescale', 'pcoupltype': 'isotropic', 'tau-p': '0.5',
               'ref-p': '1.0', 'compressibility': '4.5e-5'}
    npt = replace(nvt, changes, remove=('gen-temp', 'gen-seed'))
    params(npt)
    sources = []
    for apt, source in SOURCES.items():
        dest = ROOT / 'inputs' / ('apt{}'.format(apt))
        dest.mkdir(parents=True, exist_ok=False)
        files = [(source / 'output/em/em.gro', dest / 'em.gro')]
        files += [(source / 'runlog' / name, dest / name) for name in required]
        evidence = []
        for old, new in files:
            shutil.copy2(str(old), str(new))
            assert sha(old) == sha(new)
            evidence.append({'source': str(old), 'copy': str(new), 'sha256': sha(new)})
        shutil.copytree(str(FF), str(dest / FF.name))
        sources.append({'aptamer': apt, 'source': str(source), 'files': evidence})
    (ROOT / 'original_mdp').mkdir(exist_ok=True)
    for name in ['nvt.mdp', 'npt.mdp', 'md.mdp', 'em.mdp', 'ions.mdp']:
        shutil.copy2(str(BASE / 'mdp' / name), str(ROOT / 'original_mdp' / name))
    tasks = []
    for rep in range(1, 4):
        for apt in range(1, 6):
            work = ROOT / 'runs' / ('apt{}'.format(apt)) / ('rep{:02d}'.format(rep))
            for directory in ['work', 'mdp', 'nvt', 'npt', 'md', 'analysis']:
                (work / directory).mkdir(parents=True, exist_ok=False)
            seed = 20261104 + apt * 100 + rep
            repeat_nvt = replace(nvt, {'gen-seed': str(seed)})
            diff = {k for k in set(params(nvt)) | set(params(repeat_nvt))
                    if params(nvt).get(k) != params(repeat_nvt).get(k)}
            assert diff == {'gen-seed'}
            (work / 'mdp/nvt.mdp').write_text(repeat_nvt)
            (work / 'mdp/npt.mdp').write_text(npt)
            shutil.copy2(str(BASE / 'mdp/md.mdp'), str(work / 'mdp/md.mdp'))
            assert sha(work / 'mdp/md.mdp') == sha(BASE / 'mdp/md.mdp')
            item = {'task_id': len(tasks) + 1, 'aptamer': apt, 'replicate': rep,
                    'velocity_seed': seed, 'run_dir': str(work),
                    'input_dir': str(ROOT / 'inputs' / ('apt{}'.format(apt))),
                    'source_dir': str(SOURCES[apt]),
                    'mdp_sha256': {name: sha(work / 'mdp' / name)
                                   for name in ['nvt.mdp', 'npt.mdp', 'md.mdp']}}
            (work / 'task.json').write_text(json.dumps(item, indent=2))
            tasks.append(item)
    manifest = {'root': str(ROOT), 'tasks': tasks, 'sources': sources,
                'count': 15, 'production_ns_per_run': 100,
                'nvt_ps': 500, 'added_npt_ps': 2000,
                'npt_parameters': changes,
                'scientific_change': 'Insert NPT before unchanged 100-ns NVT production',
                'replication_change': 'Independent recorded NVT velocity seeds',
                'em': 'Reuse each candidate existing minimized coordinates/topology unchanged',
                'apt1_baseline': '20261023 rebuilt Apt1, not the historical Apt1 trajectory',
                'original_md_sha256': sha(BASE / 'mdp/md.mdp'),
                'forcefield_source': str(FF)}
    (ROOT / 'logs').mkdir(exist_ok=True)
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'prepared': 15, 'root': str(ROOT)}, indent=2))


if __name__ == '__main__':
    main()
