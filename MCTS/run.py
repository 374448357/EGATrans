"""Run the recovered NAMatch MCTS search on one explicitly selected protein."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_initial(path, min_len):
    import pandas as pd
    frame = pd.read_csv(path)
    if 'Aptamer_Sequence' not in frame:
        raise ValueError('Initial CSV requires Aptamer_Sequence')
    sequences = []
    for value in frame.Aptamer_Sequence.dropna():
        # Preserve source normalization and order; do not sort by saved scores.
        sequence = ''.join(x for x in str(value).upper().replace('U', 'T') if x in 'ATCG')
        if len(sequence) >= min_len:
            sequences.append(sequence)
    if not sequences:
        raise ValueError('No usable initial sequences; use --random-initialization explicitly if intended')
    if any(len(s) > 1700 for s in sequences):
        raise ValueError('Initial sequence exceeds the model positional limit (1700)')
    return sequences


def main(argv=None):
    cfg = json.loads((ROOT / 'MCTS/config.json').read_text())
    defaults = cfg['defaults']
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protein-id', required=True, help='Embedding label; bundled examples: CD4, HIV-RT, Thrombin, MS2CoatProtein')
    p.add_argument('--checkpoint', type=Path, required=True, help='Historical screening state_dict, not a main-workflow fold checkpoint')
    p.add_argument('--protein-embedding', type=Path, required=True, help='Tensor dictionary containing representations[36]')
    initial = p.add_mutually_exclusive_group()
    initial.add_argument('--initial-sequences', type=Path, help='CSV with Aptamer_Sequence; defaults to bundled target input')
    initial.add_argument('--random-initialization', action='store_true', help='Explicitly start from one random 45-base sequence')
    p.add_argument('--output', type=Path, required=True, help='New output directory (never overwritten)')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=1, help='PyTorch CPU threads')
    for key in ['seed', 'min_len', 'max_len', 'iterations', 'num_expand', 'eval_batch_size', 'save_min_high_count']:
        p.add_argument('--' + key.replace('_', '-'), type=int, default=defaults[key])
    for key in ['c_puct', 'save_threshold']:
        p.add_argument('--' + key.replace('_', '-'), type=float, default=defaults[key])
    p.add_argument('--allow-unverified-assets', action='store_true', help='Allow new/recomputed assets; record that they differ from the recovered reference')
    p.add_argument('--dry-run', action='store_true', help='Validate paths, checksums and initial CSV; no model loading/search or output writes')
    a = p.parse_args(argv)
    if not (1 <= a.min_len <= a.max_len <= 1700):
        p.error('Require 1 <= min-len <= max-len <= 1700')
    if a.iterations < 0 or min(a.num_expand, a.eval_batch_size, a.threads) < 1:
        p.error('iterations must be nonnegative; num-expand, eval-batch-size and threads must be positive')
    if not (0 <= a.seed < 2**32):
        p.error('seed must be in [0, 2**32)')
    if not (math.isfinite(a.c_puct) and a.c_puct >= 0 and 0 <= a.save_threshold <= 1 and 0 <= a.save_min_high_count <= 100):
        p.error('Invalid UCT constant or save threshold/count')
    if a.random_initialization and not a.min_len <= defaults['random_initial_length'] <= a.max_len:
        p.error('Random initialization uses the historical length45; bounds must include45')
    if a.output.exists():
        p.error('Output already exists; choose a new path')
    initial_path = None
    initial_sequences = None
    if not a.random_initialization:
        if a.initial_sequences is None and a.protein_id not in cfg['proteins']:
            p.error('Supply --initial-sequences or --random-initialization for a new protein')
        initial_path = a.initial_sequences or ROOT / 'MCTS/inputs' / (a.protein_id + '_top100_aptamers.csv')
        initial_sequences = read_initial(initial_path, a.min_len)
    hashes = {'checkpoint': sha(a.checkpoint), 'protein_embedding': sha(a.protein_embedding)}
    matches = {'checkpoint': hashes['checkpoint'] == cfg['checkpoint']['sha256'],
               'protein_embedding': hashes['protein_embedding'] == cfg['proteins'].get(a.protein_id, {}).get('sha256')}
    if not all(matches.values()) and not a.allow_unverified_assets:
        p.error('Assets differ from recovered screening profile: ' + str(matches) +
                '. Check layer36/target/checkpoint; use --allow-unverified-assets only for an intentional new run.')
    if initial_path:
        hashes['initial_sequences'] = sha(initial_path)
    report = dict(profile=cfg['profile'], protein_id=a.protein_id, feature_layer=36,
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                  input_sha256=hashes, reference_asset_matches=matches,
                  initial_csv=str(initial_path.resolve()) if initial_path else None,
                  initial_count=len(initial_sequences) if initial_sequences else 1,
                  boundary='New search output; not a reproduction claim for the archived CSVs.')
    if a.dry_run:
        print(json.dumps(report, indent=2))
        return

    import numpy as np
    import pandas as pd
    import torch
    from MCTS.core import Node, MCTS_AptaGen
    from MCTS.model import DualSeqAttentionDecoder
    from MCTS.seed import seed_everything
    torch.set_num_threads(a.threads)
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    seed_everything(a.seed)
    model = DualSeqAttentionDecoder(**cfg['model'])
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True), strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Checkpoint contains nonfinite values')
    model.to(a.device).eval()
    features = torch.load(a.protein_embedding, map_location='cpu', weights_only=True)
    if features.get('label') != a.protein_id:
        raise ValueError('Embedding label does not match --protein-id')
    value = features.get('representations', {}).get(36)
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] != 2560:
        raise ValueError('Expected representations[36] with shape [protein_length,2560]')
    if not 1 <= value.shape[0] <= 1700 or not torch.isfinite(value).all():
        raise ValueError('Protein feature is empty, nonfinite or exceeds 1700 residues')
    if initial_sequences is None:
        initial_sequences = [''.join(np.random.choice(['A', 'T', 'C', 'G'], size=45))]
    root = Node(initial_sequences[0])
    nodes = [root]
    for sequence in initial_sequences[1:]:
        child = Node(sequence, parent=root)
        root.children.append(child)
        nodes.append(child)
    search = MCTS_AptaGen(model, value.float().unsqueeze(0), a.device,
                          a.min_len, a.max_len, a.eval_batch_size)
    scores = search.evaluate_batch(initial_sequences)
    for node, score in zip(nodes, scores):
        node.backpropagate(score)
    best_sequence, best_score, all_sequences = search.search(root, a.iterations, a.num_expand, a.c_puct)
    results = pd.DataFrame(all_sequences, columns=['Aptamer_Sequence', 'Binding_Probability'])
    results = results.drop_duplicates(subset=['Aptamer_Sequence']).sort_values('Binding_Probability', ascending=False)
    if not np.isfinite(results.Binding_Probability).all():
        raise ValueError('Search produced nonfinite scores')
    top = results.head(100)
    high_count = int((top.Binding_Probability > a.save_threshold).sum())
    report.update(best_sequence=best_sequence, best_score=float(best_score), unique_sequences=len(results),
                  above_threshold=high_count, qualifies=high_count >= a.save_min_high_count,
                  protein_feature_shape=list(value.shape), python=sys.version.split()[0],
                  torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__)
    a.output.mkdir(parents=True, exist_ok=False)
    # Always retain an audit result; qualifying export retains the source >0.95/10 rule.
    results.to_csv(a.output / 'all_candidates.csv', index=False)
    top.to_csv(a.output / 'top100.csv', index=False)
    if report['qualifies']:
        top.to_csv(a.output / 'qualified_top100.csv', index=False)
    (a.output / 'run.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
