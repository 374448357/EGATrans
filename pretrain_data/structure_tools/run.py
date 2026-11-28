"""Portable CIF conversion / FoldX RNAScan entry; external tools and structures required."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    cif = sub.add_parser('cif-to-pdb', help='Convert one CIF into a new PDB file')
    cif.add_argument('--input', type=Path, required=True)
    cif.add_argument('--output', type=Path, required=True)
    cif.add_argument('--dry-run', action='store_true')
    scan = sub.add_parser('rna-scan', help='Run the historical FoldX RNAScan flags for one existing PDB')
    scan.add_argument('--input', type=Path, required=True)
    scan.add_argument('--output', type=Path, required=True, help='New directory')
    scan.add_argument('--foldx', type=Path, required=True, help='FoldX executable')
    scan.add_argument('--foldx-workdir', type=Path, required=True, help='Directory containing FoldX auxiliary resources')
    scan.add_argument('--output-prefix', default='0', help='Original scan prefix for model_idx_0 was 0')
    scan.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    a.input = a.input.resolve()
    a.output = a.output.resolve()
    if not a.input.is_file():
        p.error('Input does not exist')
    if a.output.exists():
        p.error('Output exists; choose a new file/directory')
    if a.command == 'cif-to-pdb':
        if a.dry_run:
            print(json.dumps(dict(input=str(a.input), output=str(a.output))))
            return
        # Preserve historical CIF parser and coordinate serialization.
        from pretrain_data.structure_tools.cif2pdb import cif_to_pdb
        a.output.parent.mkdir(parents=True, exist_ok=True)
        cif_to_pdb((str(a.input), str(a.output)))
        return
    a.foldx = a.foldx.resolve()
    a.foldx_workdir = a.foldx_workdir.resolve()
    if not a.foldx.is_file() or not a.foldx_workdir.is_dir():
        p.error('FoldX executable / resource directory is missing')
    if not a.output_prefix or any(c in a.output_prefix for c in '/\\\r\n'):
        p.error('output-prefix must be a filename component')
    cmd = [str(a.foldx), '--command=RNAScan', '--pdb=' + a.input.name,
           '--complexWithRNA=true', '--pdb-dir=' + str(a.input.parent),
           '--output-dir=' + str(a.output), '--output-file=' + a.output_prefix]
    plan = dict(command=cmd, cwd=str(a.foldx_workdir))
    print(json.dumps(plan, indent=2))
    if a.dry_run:
        return
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'command.json').write_text(json.dumps(plan, indent=2) + '\n')
    with (a.output / 'foldx.log').open('w') as log:
        subprocess.run(cmd, cwd=a.foldx_workdir, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
