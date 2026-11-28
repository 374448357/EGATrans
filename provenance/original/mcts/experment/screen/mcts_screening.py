import sys
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
import math
from tqdm import tqdm
from typing import List, Optional, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from DataSet.data import seq_to_onehot
from module.test_model import DualSeqAttentionDecoder
from utils import seed_everything, get_parser


CHAR_RNA_SET = {'A': 1, 'T': 2, 'C': 3, 'G': 4,
                'a': 1, 't': 2, 'c': 3, 'g': 4,
                'N': 0, '_': 0, '-': 0, 'B': 0}

PROTEIN_LIST = ['CD4','HIV-RT','Thrombin','MS2CoatProtein',]

# PROTEIN_LIST = [
#     'E.Coli_rho_factor',
#     'Envelope_glycoprotein_GP120',
#     'DNA_mismatch_repair_protein_MutS',
#     'HIV-1_Rev_binding_protein',
#     'Keratinocyte_growth_factor',
#     'Oncostatin_M',
#     'Streptavidin',
#     'angiopoietin_2',
#     'TetR',
#     'AlkB',
#     'Anthrax_Protective_Antigen',
#     'hnps_PLA2',
#     'Human_Thrombin',
#     'Thrombin',
#     'σ70_subunit_Escherichia_coli_RNA_polymerase',
#     'CD4',
#     'HIV-1-RT',
#     'HIV-RT',
#     'MS2CoatProtein',
#     'PAI1',
#     'Variant_surface_glycoprotein'
# ]


class Node:
    def __init__(self, sequence: str, parent: Optional['Node'] = None):
        self.sequence = sequence
        self.parent = parent
        self.children = []
        self.visits = 0
        self.total_score = 0.0
        self.actual_score = None
        self.best_score = 0.0

    @property
    def average_score(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.total_score / self.visits

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def select_child(self, c_puct: float = 2.0) -> 'Node':
        best_score = -float('inf')
        best_child = None

        for child in self.children:
            if child.visits == 0:
                uct_score = float('inf')
            else:
                uct_score = child.average_score + c_puct * math.sqrt(
                    math.log(self.visits) / child.visits
                )

            if uct_score > best_score:
                best_score = uct_score
                best_child = child

        return best_child if best_child is not None else self

    def backpropagate(self, score: float):
        self.actual_score = score
        current_node = self
        while current_node is not None:
            current_node.visits += 1
            current_node.total_score += score
            if score > current_node.best_score:
                current_node.best_score = score
            current_node = current_node.parent

    def get_all_sequences_with_scores(self) -> List[tuple]:
        all_seqs = []
        stack = [self]
        while stack:
            node = stack.pop()
            if node.actual_score is not None:
                all_seqs.append((node.sequence, node.actual_score))
            stack.extend(reversed(node.children))
        return all_seqs


class MCTS_AptaGen:
    def __init__(self, model, protein_emb, device, min_len=35, max_len=60, eval_batch_size=32):
        self.model = model
        self.protein_emb = protein_emb
        self.device = device
        self.min_len = min_len
        self.max_len = max_len
        self.eval_batch_size = eval_batch_size
        self.cache: Dict[str, float] = {}

    def clean_sequence(self, sequence: str) -> str:
        valid_bases = {'A', 'T', 'C', 'G'}
        cleaned = []
        for c in sequence.upper():
            if c in valid_bases:
                cleaned.append(c)
        return ''.join(cleaned)

    def apply_constrained_mutation(self, sequence: str) -> str:
        bases = ['A', 'T', 'C', 'G']
        seq_list = list(sequence)
        seq_len = len(seq_list)

        m_type = np.random.choice(['sub', 'ins', 'del'], p=[0.5, 0.35, 0.15])

        if m_type == 'del' and seq_len <= self.min_len:
            m_type = 'sub'
        if m_type == 'ins' and seq_len >= self.max_len:
            m_type = 'sub'

        if m_type == 'sub':
            if seq_len > 0:
                num_mutations = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
                for _ in range(num_mutations):
                    pos = np.random.randint(seq_len)
                    current_base = seq_list[pos]
                    new_base = np.random.choice([b for b in bases if b != current_base])
                    seq_list[pos] = new_base

        elif m_type == 'ins' and seq_len < self.max_len:
            num_inserts = np.random.choice([1, 2], p=[0.7, 0.3])
            for _ in range(num_inserts):
                if len(seq_list) >= self.max_len:
                    break
                pos = np.random.randint(len(seq_list) + 1)
                base = np.random.choice(bases)
                seq_list.insert(pos, base)

        elif m_type == 'del' and seq_len > self.min_len:
            num_deletes = np.random.choice([1, 2], p=[0.7, 0.3])
            for _ in range(num_deletes):
                if len(seq_list) <= self.min_len:
                    break
                pos = np.random.randint(len(seq_list))
                del seq_list[pos]

        result = ''.join(seq_list)
        if len(result) < self.min_len:
            result = result + ''.join(np.random.choice(bases, size=self.min_len - len(result)))
        if len(result) > self.max_len:
            result = result[:self.max_len]

        return result

    def evaluate_batch(self, sequences: List[str]) -> List[float]:
        new_seqs = [s for s in sequences if s not in self.cache]
        
        if new_seqs:
            all_probs = []
            num_batches = (len(new_seqs) + self.eval_batch_size - 1) // self.eval_batch_size
            
            with torch.no_grad():
                for i in range(num_batches):
                    start_idx = i * self.eval_batch_size
                    end_idx = min((i + 1) * self.eval_batch_size, len(new_seqs))
                    batch_seqs = new_seqs[start_idx:end_idx]
                    
                    aptamer_onehot = seq_to_onehot(batch_seqs).to(self.device)
                    protein_batch = self.protein_emb.repeat(len(batch_seqs), 1, 1).to(self.device)
                    
                    outputs, _, _ = self.model(aptamer_onehot, protein_batch)
                    probs = torch.sigmoid(outputs).squeeze(1).cpu().numpy()
                    
                    all_probs.extend(probs)
            
            for s, p in zip(new_seqs, all_probs):
                penalty = 0.0
                seq_len = len(s)
                if seq_len < self.min_len:
                    penalty = 0.5 * (self.min_len - seq_len) / self.min_len
                self.cache[s] = max(0.0, p - penalty)
        
        return [self.cache[s] for s in sequences]

    def select_best_leaf(self, root: Node, c_puct: float = 2.0) -> Node:
        current_node = root
        while not current_node.is_leaf():
            current_node = current_node.select_child(c_puct)
        return current_node

    def search(self, root: Node, iterations: int, num_expand: int, c_puct: float = 2.0) -> tuple:
        all_sequences_with_scores = root.get_all_sequences_with_scores()
        if all_sequences_with_scores:
            best_score = max(score for _, score in all_sequences_with_scores)
            best_sequence = max(all_sequences_with_scores, key=lambda x: x[1])[0]
        else:
            best_score = 0.0
            best_sequence = root.sequence

        with tqdm(range(iterations), desc="MCTS Search") as pbar:
            for iteration in pbar:
                leaf = self.select_best_leaf(root, c_puct)

                if leaf.actual_score is None:
                    scores = self.evaluate_batch([leaf.sequence])
                    leaf.backpropagate(scores[0])
                    if scores[0] > best_score:
                        best_score = scores[0]
                        best_sequence = leaf.sequence

                child_sequences = []
                for _ in range(num_expand * 2):
                    mutated_seq = self.apply_constrained_mutation(leaf.sequence)
                    if mutated_seq not in child_sequences and mutated_seq != leaf.sequence:
                        child_sequences.append(mutated_seq)
                        if len(child_sequences) >= num_expand:
                            break

                for seq in child_sequences:
                    child = Node(seq, parent=leaf)
                    leaf.children.append(child)

                all_seqs_to_eval = [leaf.sequence] if leaf.actual_score is None else []
                all_seqs_to_eval.extend(child_sequences)
                
                if all_seqs_to_eval:
                    scores = self.evaluate_batch(all_seqs_to_eval)
                    
                    idx = 0
                    if leaf.actual_score is None:
                        leaf.backpropagate(scores[idx])
                        if scores[idx] > best_score:
                            best_score = scores[idx]
                            best_sequence = leaf.sequence
                        idx += 1
                    
                    for child in leaf.children:
                        child.backpropagate(scores[idx])
                        if scores[idx] > best_score:
                            best_score = scores[idx]
                            best_sequence = child.sequence
                        idx += 1

                pbar.set_postfix({'Best Score': f'{best_score:.4f}', 'Cache Size': len(self.cache)})

        all_sequences = root.get_all_sequences_with_scores()
        all_sequences_sorted = sorted(all_sequences, key=lambda x: x[1], reverse=True)

        return best_sequence, best_score, all_sequences_sorted


def load_initial_aptamers_for_protein(protein_id: str, model_results_dir: str, min_length: int = 35) -> List[str]:
    safe_protein_name = protein_id.replace('/', '_').replace('\\', '_')
    csv_file = os.path.join(model_results_dir, f'{safe_protein_name}_top100_aptamers.csv')

    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)
        aptamers = df['Aptamer_Sequence'].tolist()

        cleaned_aptamers = []
        for seq in aptamers:
            valid_bases = {'A', 'T', 'C', 'G'}
            cleaned = []
            for c in seq.upper():
                if c == 'U':
                    cleaned.append('T')
                elif c in valid_bases:
                    cleaned.append(c)
            cleaned_seq = ''.join(cleaned)
            if len(cleaned_seq) >= min_length:
                cleaned_aptamers.append(cleaned_seq)

        print(f"Loaded {len(cleaned_aptamers)} valid initial aptamers from {csv_file}")
        return cleaned_aptamers
    else:
        print(f"Warning: No initial aptamers found for {protein_id}, using random initialization")
        return []


def load_model(model_path, device):
    args = get_parser()
    model = DualSeqAttentionDecoder(
        input_dim_apta=6,
        input_dim_protein=2560,
        d_model=256,
        nhead=8,
        num_encoder_layers=3,
        dim_feedforward=256,
        num_classes=1,
        max_len=1700
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model


def load_protein_embedding(protein_id, embedding_dir):
    embedding_file = os.path.join(embedding_dir, f'{protein_id}.pt')
    if not os.path.exists(embedding_file):
        print(f"Warning: Protein embedding not found: {embedding_file}, skipping...")
        return None

    protein_data = torch.load(embedding_file)
    protein_embedding = protein_data['representations'][36]

    return protein_embedding.unsqueeze(0)


def mcts_screening():
    args = get_parser()
    
    random_seed = args.seed
    seed_everything(random_seed)
    print(f"Using random seed: {random_seed}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model_path = os.path.join('saved_model', 'DualSeqAttentionDecoder', '42', 'best_model.pt')
    output_dir = '/home/yx/code/NAMatch/experment/screen/mcts_results'
    model_results_dir = '/home/yx/code/NAMatch/experment/screen/model_results'
    os.makedirs(output_dir, exist_ok=True)

    MIN_LENGTH = 30
    MAX_LENGTH = 80
    
    MCTS_ITERATIONS = 5000
    MCTS_NUM_EXPAND = 10
    MCTS_C_PUCT = 0.5
    SAVE_THRESHOLD = 0.95
    SAVE_MIN_HIGH_COUNT = 10

    print(f"Loading model from {model_path}")
    model = load_model(model_path, device)

    print(f"\nStarting MCTS-based generation for {len(PROTEIN_LIST)} proteins")
    print(f"Sequence constraints: min={MIN_LENGTH}bp, max={MAX_LENGTH}bp, bases=ATCG only")
    print(f"MCTS parameters: iterations={MCTS_ITERATIONS}, num_expand={MCTS_NUM_EXPAND}, c_puct={MCTS_C_PUCT}")
    print(f"Save strategy: at least {SAVE_MIN_HIGH_COUNT} sequences > {SAVE_THRESHOLD}")

    for protein_id in PROTEIN_LIST:
        print(f"\n{'='*60}")
        print(f"Processing protein: {protein_id}")

        protein_embedding = load_protein_embedding(protein_id, args.esm_embedding_file)
        if protein_embedding is None:
            continue

        initial_aptamers = load_initial_aptamers_for_protein(protein_id, model_results_dir, min_length=MIN_LENGTH)

        mcts_gen = MCTS_AptaGen(
            model=model,
            protein_emb=protein_embedding,
            device=device,
            min_len=MIN_LENGTH,
            max_len=MAX_LENGTH,
            eval_batch_size=32
        )

        if initial_aptamers:
            root = Node(initial_aptamers[0])
            all_initial_nodes = [root]
            
            for seq in initial_aptamers[1:]:
                child = Node(seq, parent=root)
                root.children.append(child)
                all_initial_nodes.append(child)
        else:
            bases = ['A', 'T', 'C', 'G']
            initial_seq = ''.join(np.random.choice(bases, size=45))
            root = Node(initial_seq)
            all_initial_nodes = [root]

        print("Evaluating initial sequences...")
        initial_seqs_to_eval = [node.sequence for node in all_initial_nodes]
        initial_scores = mcts_gen.evaluate_batch(initial_seqs_to_eval)
        
        for node, score in zip(all_initial_nodes, initial_scores):
            node.backpropagate(score)

        best_score = max(initial_scores)
        best_sequence_idx = initial_scores.index(best_score)
        best_sequence = initial_seqs_to_eval[best_sequence_idx]
        print(f"Initial best score: {best_score:.6f}")

        print("Starting MCTS search")
        best_seq, best_score, all_seqs = mcts_gen.search(
            root=root,
            iterations=MCTS_ITERATIONS,
            num_expand=MCTS_NUM_EXPAND,
            c_puct=MCTS_C_PUCT
        )

        results = pd.DataFrame(all_seqs, columns=['Aptamer_Sequence', 'Binding_Probability'])
        results = results.drop_duplicates(subset=['Aptamer_Sequence'])
        results = results.sort_values('Binding_Probability', ascending=False)
        top_100 = results.head(100)

        safe_protein_name = protein_id.replace('/', '_').replace('\\', '_')
        output_path = os.path.join(output_dir, f'{safe_protein_name}_mcts_top100_aptamers.csv')

        print(f"Best sequence: {best_seq}")
        print(f"Best score: {best_score:.4f}")
        print(f"Cache size: {len(mcts_gen.cache)}")
        
        num_high_score = (top_100['Binding_Probability'] > SAVE_THRESHOLD).sum()
        print(f"Number of sequences with score > {SAVE_THRESHOLD}: {num_high_score}/{len(top_100)}")
        
        if num_high_score >= SAVE_MIN_HIGH_COUNT:
            top_100.to_csv(output_path, index=False)
            print(f"Top 100 aptamers saved to: {output_path}")
        else:
            print(f"Skipping save - only {num_high_score} sequences have score > {SAVE_THRESHOLD} (needs at least {SAVE_MIN_HIGH_COUNT})")
        
        print("\nTop 5 results:")
        print(top_100.head())
        break
    print(f"\n{'='*60}")
    print("All MCTS generations completed!")


if __name__ == '__main__':
    mcts_screening()
