"""The scheduler that ends stopped requests, driven without an engine.

vLLM's own scheduler, stepped by hand with the outputs a model runner would
send back, so these need vLLM and no GPU.
"""

import json
from unittest import mock

import pytest

pytest.importorskip("vllm")

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.utils.hashing import sha256_cbor
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from nnsight.modeling.vllm.scheduler import scheduler
from nnsight.modeling.vllm.vllm import VLLM

BLOCK_SIZE = 16
TOKEN = 5


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> str:
    """A config.json is all a scheduler reads of a model."""
    path = tmp_path_factory.mktemp("tiny-gpt2")
    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "n_embd": 8,
        "n_head": 2,
        "n_layer": 1,
        "n_positions": 64,
        "vocab_size": 128,
        "eos_token_id": 0,
    }
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def build(model_dir: str, async_scheduling: bool, **engine_args):
    # A host with no CUDA has no platform of its own to build a config for.
    device = current_platform.device_type or "cuda"
    with mock.patch.object(type(current_platform), "device_type", device), VLLM._meta_device():
        config = EngineArgs(
            model=model_dir,
            skip_tokenizer_init=True,
            async_scheduling=async_scheduling,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            **engine_args,
        ).create_engine_config()
    config.cache_config.num_gpu_blocks = 100
    return scheduler(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=[]),
        structured_output_manager=StructuredOutputManager(config),
        block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
    )


def add(engine, request_id: str, **sampling) -> None:
    engine.add_request(
        Request(
            request_id=request_id,
            client_index=0,
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=8, **sampling),
            pooling_params=None,
            block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256_cbor),
        )
    )


def update(engine, scheduled, stopped=()) -> list:
    """Hand the scheduler a step's output, one new token per request."""
    ids = list(scheduled.num_scheduled_tokens)
    output = ModelRunnerOutput(
        req_ids=ids,
        req_id_to_index={request_id: row for row, request_id in enumerate(ids)},
        sampled_token_ids=[[TOKEN] for _ in ids],
    )
    if stopped:
        output.nnsight_stopped = list(stopped)
    return [out for outputs in engine.update_from_output(scheduled, output).values() for out in outputs.outputs]


def run(engine, stop: str, at_step: int) -> tuple[dict, dict]:
    """Step to completion, naming ``stop`` as stopped on step ``at_step``."""
    tokens, reasons = {}, {}
    for step in range(1, 30):
        if not engine.get_num_unfinished_requests():
            break
        stopped = [stop] if step == at_step else []
        for out in update(engine, engine.schedule(), stopped):
            tokens[out.request_id] = tokens.get(out.request_id, 0) + len(out.new_token_ids)
            if out.finish_reason is not None:
                reasons[out.request_id] = str(out.finish_reason)
    return tokens, reasons


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("sampling", [{}, {"ignore_eos": True}, {"min_tokens": 6}])
def test_only_the_stopped_request_ends(model_dir, async_scheduling, sampling):
    engine = build(model_dir, async_scheduling)
    assert isinstance(engine, AsyncScheduler if async_scheduling else Scheduler)
    assert isinstance(engine, AsyncScheduler) == async_scheduling
    add(engine, "stops", **sampling)
    add(engine, "runs", **sampling)

    tokens, reasons = run(engine, stop="stops", at_step=2)

    assert tokens == {"stops": 2, "runs": 8}
    assert reasons == {"stops": "stop", "runs": "length"}
    assert not engine.requests


def test_a_stop_on_the_last_token_keeps_vllms_reason(model_dir):
    engine = build(model_dir, async_scheduling=False)
    add(engine, "stops")

    assert run(engine, stop="stops", at_step=8) == ({"stops": 8}, {"stops": "length"})


def test_a_step_in_flight_after_the_stop_is_discarded(model_dir):
    # Async scheduling lays out a step before the last one's output is back.
    engine = build(model_dir, async_scheduling=True)
    add(engine, "stops", ignore_eos=True)
    first = engine.schedule()
    second = engine.schedule()
    assert "stops" in second.num_scheduled_tokens

    (finished,) = update(engine, first, ["stops"])

    assert str(finished.finish_reason) == "stop"
    assert update(engine, second, ["stops"]) == []
    assert not engine.requests


class CallersScheduler(Scheduler):
    pass


def test_extends_the_callers_scheduler_cls(model_dir):
    engine = build(
        model_dir,
        async_scheduling=False,
        additional_config={"nnsight_scheduler_cls": CallersScheduler},
    )
    assert isinstance(engine, CallersScheduler)
    add(engine, "stops")

    assert run(engine, stop="stops", at_step=1)[0] == {"stops": 1}
