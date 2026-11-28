"""CPU-only encoding, mutation, deterministic-search and input-validation tests."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from MCTS.core import Node, MCTS_AptaGen
from MCTS.encoding import seq_to_onehot
from MCTS.run import read_initial


class ScoreModel(torch.nn.Module):
    def forward(self, aptamer, protein):
        return aptamer[:, :, 1].mean(dim=1, keepdim=True), None, None


class MCTSTests(unittest.TestCase):
    def test_encoding_and_padding(self):
        encoded = seq_to_onehot(['ATCGU', 'AN'])
        self.assertEqual(encoded.argmax(-1).tolist(), [[1, 2, 3, 4, 5], [1, 0, 0, 0, 0]])
        self.assertEqual(encoded.shape, (2, 5, 6))

    def test_mutation_bounds_and_reproducible_tree(self):
        def run():
            np.random.seed(9)
            search = MCTS_AptaGen(ScoreModel(), torch.zeros(1, 2, 2560), 'cpu', 30, 80, 32)
            for length in [30, 45, 80]:
                for _ in range(60):
                    sequence = search.apply_constrained_mutation('A' * length)
                    self.assertTrue(30 <= len(sequence) <= 80)
                    self.assertLessEqual(set(sequence), set('ATCG'))
            root = Node('ATCG' * 10)
            root.backpropagate(search.evaluate_batch([root.sequence])[0])
            result = search.search(root, iterations=3, num_expand=2, c_puct=0.5)
            self.assertEqual(root.visits, 7)
            self.assertEqual(len(result[2]), 7)
            self.assertTrue(all(0 <= score <= 1 for _, score in result[2]))
            return result
        self.assertEqual(run(), run())

    def test_missing_or_invalid_initial_input_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'input.csv'
            p.write_text('Aptamer_Sequence\nNN\n')
            with self.assertRaises(ValueError):
                read_initial(p, 30)
            p.write_text('Aptamer_Sequence\n' + 'U' * 32 + '\n')
            self.assertEqual(read_initial(p, 30), ['T' * 32])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
