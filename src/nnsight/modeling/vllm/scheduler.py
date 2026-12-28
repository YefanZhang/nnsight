"""End the requests whose block stopped, from inside vLLM's scheduler.

A ``tracer.stop()``, or an error in a block, is seen in the worker, and only the
scheduler can end a request: its request objects live in the engine core, and a
worker in another process holds copies. So the model runner names those requests
on the step's output, as ``nnsight_stopped``, and the scheduler installed here
finishes each as it takes that output — whatever the request's ``ignore_eos`` or
``min_tokens``.

`VLLM._load` passes `scheduler` as vLLM's ``scheduler_cls``. That replaces vLLM's
own choice of scheduler, so the choice is made again here.
"""

from __future__ import annotations

import functools
from typing import Any

from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.diffusion_scheduler import (
    DiffusionAsyncScheduler,
    DiffusionScheduler,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


def scheduler(*args: Any, **kwargs: Any) -> Any:
    """Build the scheduler this engine would have had, able to end stopped requests.

    Takes the scheduler's own arguments, and is called in the engine core, where
    vLLM has settled ``async_scheduling``. The class extended is the one the
    caller passed as ``scheduler_cls`` — which `VLLM._load` keeps in
    ``additional_config["nnsight_scheduler_cls"]`` — or vLLM's default for the
    config.
    """
    config = kwargs["vllm_config"]
    base = (config.additional_config or {}).get("nnsight_scheduler_cls")
    if isinstance(base, str):
        base = resolve_obj_by_qualname(base)
    elif base is None:
        is_async = config.scheduler_config.async_scheduling
        if config.diffusion_config is not None:
            base = DiffusionAsyncScheduler if is_async else DiffusionScheduler
        else:
            base = AsyncScheduler if is_async else Scheduler
    return _stopping(base)(*args, **kwargs)


# Cached so that one base always gives the same class.
@functools.cache
def _stopping(base: type) -> type:
    """``base``, finishing the requests a step's output names as stopped."""

    class Stopping(base):
        def update_from_output(self, scheduler_output: Any, model_runner_output: Any) -> Any:
            # Absent from a step no block stopped on.
            self.nnsight_stopped = frozenset(getattr(model_runner_output, "nnsight_stopped", ()))
            return super().update_from_output(scheduler_output, model_runner_output)

        def _update_request_with_output(
            self, request: Any, new_token_ids: list[int], is_stale: bool = False
        ) -> tuple[list[int], bool]:
            # Where vLLM decides from a step's tokens whether a request is over.
            # Ending it here takes vLLM's own path for a finished request: its
            # last output, the freeing of its blocks, and its id in the finished
            # set the runner collects from.
            new_token_ids, stopped = super()._update_request_with_output(
                request, new_token_ids, is_stale=is_stale
            )
            if request.request_id not in self.nnsight_stopped:
                return new_token_ids, stopped
            # A stop vLLM found on this step keeps the reason vLLM gave it.
            if not stopped:
                request.status = RequestStatus.FINISHED_STOPPED
            # A resumable (streaming-input) request would otherwise wait for more.
            request.resumable = False
            return new_token_ids, True

    Stopping.__name__ = Stopping.__qualname__ = f"NNsight{base.__name__}"
    return Stopping
