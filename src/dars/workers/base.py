"""The one interface every model worker implements.

A worker turns a request's inputs into a stream of outputs, one *step* at a
time. A step is the unit the scheduler can interleave: one language-model
token, one chunk of speech, one block of robot actions. Between steps the
scheduler may run another session's work (preemption) or stop pulling
(cancellation). Inside a step the worker should check the cancel token if the
step is long.

Workers run model code in a thread (``asyncio.to_thread``) so the event loop
stays responsive while a model computes.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


class WorkerError(RuntimeError):
    """Raised by a worker when a step cannot be completed."""


class CancelToken:
    """Set once; checked by workers between (or inside) steps."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self.reason: str | None = None

    def cancel(self, reason: str = "cancelled") -> None:
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()


class Worker(ABC):
    """A model behind the scheduler.

    ``name`` is the resource the worker occupies. Two workers with the same
    name share one queue; the scheduler runs ``slots`` steps on a resource at
    once (one, for a model that owns a GPU).

    A step cannot be interrupted from outside. One that exceeds
    ``step_timeout_s`` fails its request, and its slot stays occupied until the
    step returns. While every slot is stuck, new requests fail at once.
    """

    name: str = "worker"
    slots: int = 1
    step_timeout_s: float = 20.0  # a step that takes longer has hung

    def estimate_step_seconds(self, inputs: dict[str, Any]) -> float:
        """Expected compute time of one step, used to compute slack."""
        return 0.0

    def estimate_first_step_seconds(self, inputs: dict[str, Any]) -> float:
        """Expected time to the first output, when it differs from later steps."""
        return self.estimate_step_seconds(inputs)

    def estimate_steps(self, inputs: dict[str, Any]) -> int | None:
        """Expected number of steps, or ``None`` if unknown."""
        return None

    async def warmup(self) -> None:
        """Load the model. Called once before the first request."""
        return None

    async def close(self) -> None:
        """Release the model. Called once when the scheduler stops."""
        return None

    @abstractmethod
    def run(self, inputs: dict[str, Any], cancel: CancelToken) -> AsyncIterator[Any]:
        """Yield one output per step. Return when the work is complete.

        The scheduler adds ``inputs["deadline"]`` (seconds on its clock) so a
        worker whose engine queues requests itself can order them the same way.
        """
        raise NotImplementedError
