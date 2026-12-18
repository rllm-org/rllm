"""rollout-mean loss aggregation on the verl backend: every rollout weighs the same and averages over
its action tokens, however it was split into training rows."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

from rllm.trainer.verl.verl_backend import _count_rollouts, _scale_advantages_by_rollout_tokens

CLIP_LOW, CLIP_HIGH, CLIP_C = 0.2, 0.28, 3.0


def _batch(row_tokens: list[int], episode_ids: list[str], advantages: list[float], width: int = 8) -> DataProto:
    """Rows whose first row_tokens[i] response positions are action tokens."""
    mask = torch.zeros(len(row_tokens), width)
    for i, n in enumerate(row_tokens):
        mask[i, :n] = 1
    n_rows = len(row_tokens)
    return DataProto(
        batch=TensorDict(
            {
                "prompts": torch.zeros(n_rows, 2, dtype=torch.long),
                "response_mask": mask,
                "advantages": torch.tensor(advantages).unsqueeze(-1) * mask,
            },
            batch_size=[n_rows],
        ),
        non_tensor_batch={
            "episode_ids": np.array(episode_ids, dtype=object),
            "is_pad_step": np.zeros(n_rows, dtype=bool),
            "is_last_step": np.ones(n_rows, dtype=bool),
            "is_valid": np.ones(n_rows, dtype=bool),
        },
    )


def _token_losses(ratio: torch.Tensor, advantage: float) -> torch.Tensor:
    """PPO's clipped objective per token, with the dual clip for negative advantages."""
    clipped = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - CLIP_LOW, 1 + CLIP_HIGH))
    return torch.minimum(clipped, torch.full_like(ratio, -advantage * CLIP_C)) if advantage < 0 else clipped


def _verl_loss(batch: DataProto, log_prob: torch.Tensor, old_log_prob: torch.Tensor, n_rollouts: int) -> torch.Tensor:
    config = OmegaConf.create(
        {
            "clip_ratio": CLIP_LOW,
            "clip_ratio_low": CLIP_LOW,
            "clip_ratio_high": CLIP_HIGH,
            "clip_ratio_c": CLIP_C,
            "global_batch_info": {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": n_rollouts},
        }
    )
    loss, _ = compute_policy_loss_vanilla(old_log_prob, log_prob, batch.batch["advantages"], batch.batch["response_mask"], "seq-mean-token-sum", config)
    return loss


def test_scale_and_count_follow_rollouts_not_rows():
    """a:0 has three rows (6 action tokens), a:1 one (4); the pad row repeats a:0 with no tokens."""
    batch = _batch([3, 2, 4, 1, 0], ["a:0", "a:0", "a:1", "a:0", "a:0"], [1.0, 1.0, -0.5, 1.0, 0.0])
    batch.non_tensor_batch["is_pad_step"][4] = True

    _scale_advantages_by_rollout_tokens(batch)

    advantages = batch.batch["advantages"]
    assert torch.allclose(advantages[0, :3], torch.full((3,), 1 / 6))
    assert torch.allclose(advantages[3, :1], torch.full((1,), 1 / 6))
    assert torch.allclose(advantages[2, :4], torch.full((4,), -0.5 / 4))
    assert advantages[0, 3:].abs().sum() == 0 and advantages[4].abs().sum() == 0
    assert _count_rollouts(batch) == 2


@pytest.mark.parametrize("split", [[3, 5], [8], [1, 1, 6]])
def test_loss_matches_definition_for_any_split(split):
    """L = (1/R) * sum_i (1/N_i) * sum_{t in rollout i} l_t, and its gradient, for rollout a:0
    split into rows in different ways beside rollout a:1."""
    rng = np.random.default_rng(0)
    tokens_a0, tokens_a1, adv_a0, adv_a1 = 8, 4, 0.7, -1.3
    ratio_a0 = torch.exp(torch.tensor(rng.normal(0.0, 0.3, tokens_a0), dtype=torch.float32))
    ratio_a1 = torch.exp(torch.tensor(rng.normal(0.0, 0.3, tokens_a1), dtype=torch.float32))

    rows = split + [tokens_a1]
    width = max(rows)
    batch = _batch(rows, ["a:0"] * len(split) + ["a:1"], [adv_a0] * len(split) + [adv_a1], width=width)
    _scale_advantages_by_rollout_tokens(batch)

    log_ratio = torch.zeros(len(rows), width)
    offsets = np.cumsum([0] + split)
    for i, n in enumerate(split):
        log_ratio[i, :n] = ratio_a0[offsets[i] : offsets[i] + n].log()
    log_ratio[-1, :tokens_a1] = ratio_a1.log()
    log_prob = log_ratio.clone().requires_grad_(True)
    loss = _verl_loss(batch, log_prob, torch.zeros_like(log_prob), n_rollouts=2)
    loss.backward()

    ref_log_a0 = ratio_a0.log().clone().requires_grad_(True)
    ref_log_a1 = ratio_a1.log().clone().requires_grad_(True)
    reference = (_token_losses(ref_log_a0.exp(), adv_a0).mean() + _token_losses(ref_log_a1.exp(), adv_a1).mean()) / 2
    reference.backward()

    assert torch.allclose(loss, reference, atol=1e-6)
    grad_a0 = torch.cat([log_prob.grad[i, :n] for i, n in enumerate(split)])
    assert torch.allclose(grad_a0, ref_log_a0.grad, atol=1e-6)
    assert torch.allclose(log_prob.grad[-1, :tokens_a1], ref_log_a1.grad, atol=1e-6)
