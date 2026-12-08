import pytest
from omegaconf import OmegaConf

from rllm.trainer.verl.verl_backend import VerlBackend


def _make_config(*, remote_enabled: bool, partial_rollout: bool):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"mode": "async"}},
            "rllm": {
                "async_training": {
                    "enable": True,
                    "mini_batch_size": 8,
                    "fwd_bwd_group_size": 8,
                    "partial_rollout": partial_rollout,
                },
                "remote_runtime": {"enabled": remote_enabled},
                "stepwise_advantage": {"mode": "broadcast"},
                "algorithm": {"rollout_correction": {}},
            },
            "algorithm": {},
            "reward": {"reward_model": {"enable": False}},
        }
    )


def _backend(config) -> VerlBackend:
    # Bypass __init__ (heavy: builds dataloaders, worker groups) — validate_config
    # only reads self.config and self.is_separated.
    be = VerlBackend.__new__(VerlBackend)
    be.is_separated = True
    be.config = config
    return be


def test_partial_rollout_with_remote_runtime_raises():
    be = _backend(_make_config(remote_enabled=True, partial_rollout=True))
    with pytest.raises(ValueError, match="partial_rollout"):
        be.validate_config()


def test_partial_rollout_disabled_with_remote_runtime_ok():
    be = _backend(_make_config(remote_enabled=True, partial_rollout=False))
    be.validate_config()


def test_partial_rollout_without_remote_runtime_ok():
    be = _backend(_make_config(remote_enabled=False, partial_rollout=True))
    be.validate_config()


def _rollout_mean_backend(*, separated: bool = False, ppo_mini_batch_size: int = 4, balance_batch: bool = True, entropy_coeff: float = 0.0, use_kl_loss: bool = False) -> VerlBackend:
    be = VerlBackend.__new__(VerlBackend)
    be.is_separated = separated
    be.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"mode": "async"}, "actor": {"ppo_mini_batch_size": ppo_mini_batch_size, "entropy_coeff": entropy_coeff, "use_kl_loss": use_kl_loss}},
            "data": {"train_batch_size": 4},
            "trainer": {"balance_batch": balance_batch},
            "rllm": {"stepwise_advantage": {"mode": "broadcast"}, "algorithm": {"loss_agg_mode": "rollout-mean", "rollout_correction": {}}},
            "algorithm": {},
            "reward": {"reward_model": {"enable": False}},
        }
    )
    return be


def test_rollout_mean_with_one_balanced_update_per_batch_ok():
    _rollout_mean_backend().validate_config()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"separated": True}, "synchronous"),
        ({"ppo_mini_batch_size": 2}, "one update per batch"),
        ({"balance_batch": False}, "balance_batch"),
        ({"entropy_coeff": 0.01}, "entropy_coeff"),
        ({"use_kl_loss": True}, "kl_beta"),
    ],
)
def test_rollout_mean_rejects_what_breaks_its_per_rollout_average(kwargs, message):
    # Called directly: validate_config checks the separated path's cupy dependency first.
    with pytest.raises(ValueError, match=message):
        _rollout_mean_backend(**kwargs)._validate_rollout_mean()
