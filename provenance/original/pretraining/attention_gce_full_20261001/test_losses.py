"""Small CPU arithmetic tests; model execution belongs to the GPU job."""
import unittest
import torch
from losses import generalized_error, weighted_error_sum


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.pred = torch.tensor([0.2, 0.8, 3., -1., 0.1], dtype=torch.float64, requires_grad=True)
        self.target = torch.tensor([0., 0.3, 0.5, 0.9, 0.8], dtype=torch.float64)
        self.weight = torch.tensor([0.1, 0.25, 0.4, 0.1, 0.25], dtype=torch.float64)

    def test_exact_per_sample_formula(self):
        error = (self.pred - self.target).square()
        expected = (self.weight * ((1 + error).pow(0.7) - 1) / 0.7).sum()
        actual = weighted_error_sum(self.pred, self.target, self.weight)
        torch.testing.assert_close(actual, expected)
        wrong_reduce_first = generalized_error((self.weight * error).mean()) * len(error)
        self.assertGreater(abs(float(actual - wrong_reduce_first)), 0.01)

    def test_q_one_and_zero(self):
        error = (self.pred - self.target).square()
        torch.testing.assert_close(generalized_error(error, 1), error)
        torch.testing.assert_close(generalized_error(error, 0), torch.log1p(error))

    def test_weight_after_transform(self):
        zero = torch.zeros_like(self.weight)
        self.assertEqual(float(weighted_error_sum(self.pred, self.target, zero)), 0.)
        torch.testing.assert_close(weighted_error_sum(self.pred, self.target, self.weight * 3),
                                   weighted_error_sum(self.pred, self.target, self.weight) * 3)

    def test_microbatch_sum_and_gradient(self):
        direct = weighted_error_sum(self.pred, self.target, self.weight) / len(self.pred)
        chunks = sum(weighted_error_sum(self.pred[i:i+2], self.target[i:i+2], self.weight[i:i+2])
                     for i in range(0, len(self.pred), 2)) / len(self.pred)
        torch.testing.assert_close(chunks, direct)
        grad = torch.autograd.grad(direct, self.pred, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(chunks, self.pred)[0])
        expected = 2 * self.weight * (self.pred - self.target) * (1 + (self.pred - self.target).square()).pow(-0.3) / len(self.pred)
        torch.testing.assert_close(grad, expected)

    def test_two_heads_are_mean_not_transform_of_mean(self):
        a = weighted_error_sum(self.pred, self.target, self.weight)
        b = weighted_error_sum(self.pred + 0.4, self.target, self.weight)
        error = torch.stack([(self.pred - self.target).square(), (self.pred + .4 - self.target).square()])
        expected = (generalized_error(error) * self.weight).mean()
        torch.testing.assert_close((a + b) / (2 * len(self.pred)), expected)

    def test_broadcast_rejected(self):
        with self.assertRaises(ValueError):
            weighted_error_sum(self.pred[:, None], self.target, self.weight)


if __name__ == '__main__':
    unittest.main()
