"""Small CPU tests for cache retention and unchanged sequence encoding."""
import hashlib
import unittest
from unittest.mock import patch

import torch
import common as c


class CacheTests(unittest.TestCase):
    def test_retains_more_than_64_proteins(self):
        features = c.Features.__new__(c.Features)
        features.verified = set()
        features.index = {}
        records = {}
        for i in range(70):
            sequence = 'A' * (i + 1)
            key = hashlib.sha256(sequence.encode()).hexdigest()
            features.index[key] = dict(path=key, sha256='test')
            records[key] = dict(layer=33, sequence=sequence,
                                representation=torch.full((i + 1, 2560), float(i)))
        with patch.object(c, 'sha', return_value='test'), patch.object(
                c.torch, 'load', side_effect=lambda path, **kw: records[path]) as loader:
            for key in features.index:
                features.protein(key)
            first = next(iter(features.index))
            tensor = features.protein(first)
            self.assertEqual(loader.call_count, 70)
            self.assertIs(tensor, features.protein(first))
        features.protein.cache_clear()

    def test_rna_encoding_and_reuse(self):
        features = c.Features.__new__(c.Features)
        sequence = 'aTcgUN?'
        expected = torch.tensor([1, 2, 3, 4, 5, 0, 0])
        self.assertTrue(torch.equal(features.rna(sequence), expected))
        self.assertIs(features.rna(sequence), features.rna(sequence))
        features.rna.cache_clear()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
