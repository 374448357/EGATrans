"""Extract layer36 ESM2-3B features for NEW MCTS inputs from a protein FASTA."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from MCTS.run import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True, help='Local esm2_t36_3B_UR50D.pt with contact-regression companion')
    p.add_argument('--fasta', type=Path, required=True, help='FASTA identifiers become protein-id and filenames')
    p.add_argument('--output', type=Path, required=True, help='New directory')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    from Bio import SeqIO
    rows = [(r.id, str(r.seq).upper()) for r in SeqIO.parse(a.fasta, 'fasta')]
    if not rows or len({name for name, _ in rows}) != len(rows):
        p.error('FASTA must contain unique identifiers and at least one protein')
    for name, seq in rows:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
            p.error('Use simple protein identifiers: letters, numbers, underscore, dot, dash')
        if not 1 <= len(seq) <= 1022 or not set(seq) <= set('ACDEFGHIKLMNPQRSTVWYBXZUO'):
            p.error('Each protein must have 1–1022 residues; no silent truncation for new screening inputs')
    if a.output.exists():
        p.error('Output already exists')
    cfg = json.loads((ROOT / 'embedding/config.json').read_text())
    companion = a.model.with_name(a.model.stem + '-contact-regression.pt')
    if sha(a.model) != cfg['model_sha256'] or sha(companion) != cfg['contact_sha256']:
        p.error('ESM2 t36/3B or contact-regression checksum mismatch')
    report = dict(layer=36, proteins=[dict(id=n, residues=len(s)) for n, s in rows],
                  model_sha256=cfg['model_sha256'], fasta_sha256=sha(a.fasta))
    if a.dry_run:
        print(json.dumps(report, indent=2))
        return
    import torch
    import esm
    # ESM stores configuration as Namespace; keep PyTorch's weights-only loader.
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(a.model))
    if model.num_layers != 36 or model.embed_dim != 2560:
        raise ValueError('Expected ESM2 t36/3B')
    model.float().eval().requires_grad_(False).to(a.device)
    converter = alphabet.get_batch_converter()
    a.output.mkdir(parents=True, exist_ok=False)
    report['files'] = {}
    with torch.inference_mode():
        for name, sequence in rows:
            _, _, tokens = converter([(name, sequence)])
            output = model(tokens.to(a.device), repr_layers=[36], return_contacts=False)
            value = output['representations'][36][0, 1:len(sequence)+1].float().cpu().clone()
            if value.shape != (len(sequence), 2560) or not torch.isfinite(value).all():
                raise ValueError('Invalid ESM output')
            path = a.output / (name + '.pt')
            torch.save(dict(label=name, sequence=sequence, representations={36:value}), path)
            report['files'][name] = dict(path=path.name, sha256=sha(path))
    (a.output / 'features.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
