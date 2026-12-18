import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from rllm.engine import rollout
from rllm.engine.rollout import ModelOutput
from rllm.types import Episode, Step, Trajectory


@pytest.fixture
def verl_transform(monkeypatch):
    # Replace the optional veRL interfaces while running rLLM's transform on CPU.
    def pad_to_length(tensor, length, pad_value, *, left_pad):
        missing = max(0, length - tensor.shape[-1])
        padding = (missing, 0) if left_pad else (0, missing)
        return torch.nn.functional.pad(tensor, padding, value=pad_value)

    def make_batch(tensors, non_tensors, meta_info):
        return SimpleNamespace(batch=tensors, non_tensor_batch=non_tensors, meta_info=meta_info)

    monkeypatch.setitem(sys.modules, "verl.protocol", SimpleNamespace(DataProto=SimpleNamespace(from_dict=make_batch)))
    monkeypatch.setitem(sys.modules, "verl.utils.torch_functional", SimpleNamespace(pad_sequence_to_length=pad_to_length))
    monkeypatch.setitem(vars(rollout), "VerlEngine", object)

    spec = importlib.util.find_spec("rllm.trainer.verl.transform")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("first_logprobs", "second_logprobs", "expected_logprobs"),
    [
        ([-0.125, -0.25], [-0.5, -0.75], [-0.125, -0.25, 0.0, -0.5, -0.75, 0.0]),
        (None, [-0.5, -0.75], None),
        ([-0.125, -0.25], None, None),
        (None, None, None),
    ],
)
def test_merged_rollout_logprobs_require_every_turn(verl_transform, first_logprobs, second_logprobs, expected_logprobs):
    first = Step.from_model_output(ModelOutput(prompt_ids=[1, 2], completion_ids=[3, 4], logprobs=first_logprobs))
    second = Step.from_model_output(ModelOutput(prompt_ids=[1, 2, 3, 4, 5], completion_ids=[6, 7], logprobs=second_logprobs))
    episode = Episode(id="task:0", trajectories=[Trajectory(steps=[first, second], reward=1.0)])
    engine = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0), processor=None)

    batch = verl_transform.transform_episodes_to_dataproto([episode], engine, max_prompt_length=2, max_response_length=6).batch

    assert batch["responses"].tolist() == [[3, 4, 5, 6, 7, 0]]
    assert batch["response_mask"].tolist() == [[1, 1, 0, 1, 1, 0]]
    if expected_logprobs is None:
        assert "rollout_log_probs" not in batch
    else:
        torch.testing.assert_close(batch["rollout_log_probs"], torch.tensor([expected_logprobs]))
