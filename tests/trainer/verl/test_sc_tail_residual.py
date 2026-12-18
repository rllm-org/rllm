"""Enumeration checks for the proposed no-TIS tail residual diagnostic.

The diagnostic measures the logit-space expected gradient residual under unit
advantage, not the model-parameter gradient. It is not a runtime metric.
"""
import pytest
import torch

from rllm.trainer.verl.score_centering import candidate_log_probs, centered_token_loss


def enumerated_residual(logits, q, head):
    n = q.numel()
    samples = torch.arange(n)
    label_lp, head_lp, tail_lp = candidate_log_probs(logits.expand(n, -1), samples, head.expand(n, -1))
    losses, _, _ = centered_token_loss(label_lp, q.log(), head_lp, q[head].log().expand(n, -1), tail_lp, torch.ones(n))
    return torch.autograd.grad((q * losses).sum(), logits)[0]


def diagnostic_contributions(p, q, head):
    """Per-sample estimator; exact expectation computed by enumerating q."""
    tail = torch.ones_like(q, dtype=torch.bool)
    tail[head] = False
    qt, pt = q[tail].sum(), p[tail].sum()
    result = torch.zeros_like(q)
    if qt > 0:
        result[tail] = 2 * (1 - qt * p[tail] / (pt * q[tail])).clamp_min(0)
    return result


@pytest.mark.parametrize('q', [
    [0.5, 0.3, 0.16, 0.04],
    [0.5, 0.3, 0.10, 0.10],
    [0.5, 0.3, 0.04, 0.16],
    [0.45, 0.25, 0.24, 0.06],  # Unequal tail masses exercise the qt / pt correction.
])
def test_enumerated_tail_diagnostic_matches_actual_centered_gradient(q):
    # Vary both the shape and the total mass of the sampler tail.
    p = torch.tensor([0.5, 0.3, 0.1, 0.1])
    q = torch.tensor(q)
    head = torch.tensor([0, 1])
    logits = p.log().requires_grad_()
    actual = enumerated_residual(logits, q, head).abs().sum()
    estimate = (q * diagnostic_contributions(p, q, head)).sum()
    torch.testing.assert_close(actual, estimate, atol=1e-6, rtol=0)


def test_tail_diagnostic_uses_valid_token_weighted_aggregation():
    p = torch.tensor([0.5, 0.3, 0.1, 0.1])
    q = torch.tensor([0.5, 0.3, 0.16, 0.04])
    head = torch.tensor([0, 1])
    contrib = diagnostic_contributions(p, q, head)
    # Exact-frequency enumeration with one masked sample. Summing numerator
    # and denominator across workers agrees with evaluating their union.
    samples = torch.tensor([0] * 50 + [1] * 30 + [2] * 16 + [3] * 4)
    vals = contrib[samples]
    mask = torch.ones_like(vals, dtype=torch.bool)
    mask[80] = False  # Token 2 contributes to both the numerator and denominator.
    pieces = [(vals[:37] * mask[:37]).sum(), (vals[37:] * mask[37:]).sum()]
    denom = mask[:37].sum() + mask[37:].sum()
    torch.testing.assert_close(sum(pieces) / denom, vals[mask].mean())
    worker_mean = (vals[:37][mask[:37]].mean() + vals[37:][mask[37:]].mean()) / 2
    assert not torch.isclose(worker_mean, vals[mask].mean())
