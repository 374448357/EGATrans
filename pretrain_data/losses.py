"""Per-example generalized regression error, before confidence weighting."""
import torch


def generalized_error(error, q=0.7):
    if not 0 <= q <= 1:
        raise ValueError('q must be in [0, 1]')
    if q == 0:
        return torch.log1p(error)
    return torch.expm1(q * torch.log1p(error)) / q


def weighted_error_sum(prediction, target, weight, q=0.7):
    if prediction.ndim != 1 or prediction.shape != target.shape or target.shape != weight.shape:
        raise ValueError('Prediction, target and weight must be matching sample vectors')
    error = (prediction - target).square()
    return (weight * generalized_error(error, q)).sum()
