"""Unchanged Node/MCTS_AptaGen definitions from NAMatch screening (see provenance)."""
import math
from typing import Dict, List, Optional
import numpy as np
import torch
from tqdm import tqdm
from MCTS.encoding import seq_to_onehot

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
