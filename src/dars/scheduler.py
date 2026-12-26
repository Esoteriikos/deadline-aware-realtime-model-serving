"""Deadline scheduler: orders work from many sessions by slack to a deadline.

Every job is a stream of steps produced by a worker (see
:mod:`dars.workers.base`). Jobs on the same resource are interleaved one step
at a time. Before each step the scheduler picks the queued job with the least
*slack*: deadline minus estimated remaining compute. That is earliest-deadline
first corrected for how much work is left, so a long job due soon beats a
short job due a little later.

Three knobs cover the baseline and the design:

``order``
    ``"slack"`` (least slack first) or ``"fifo"`` (arrival order, the baseline).
``admission``
    reject a job at submit time when the work already ahead of it under this
    ordering cannot finish before its deadline, so hopeless work does not
    steal time from work that can still succeed.
``honor_cancel``
    stop a job as soon as its session cancels it (barge-in). The baseline
    ignores cancellation: the job runs to the end and its output is thrown
    away.

Every job gets a :class:`~dars.trace.StageRecord` in the trace.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import AsyncIterator, Awaitable, Iterable
from typing import Any, Literal

from dars.clock import Clock
from dars.trace import StageRecord, Trace
from dars.workers.base import CancelToken, Worker

log = logging.getLogger(__name__)

Order = Literal["slack", "fifo"]

_END = object()


class JobHandle:
    """What a submitter holds: an async stream of outputs plus the record."""

    def __init__(self, job: _Job) -> None:
        self._job = job
        self.outputs: asyncio.Queue[Any] = asyncio.Queue()
        self.answered: asyncio.Event = asyncio.Event()  # first output, or the end without one
        self.finished: asyncio.Event = asyncio.Event()

    @property
    def id(self) -> str:
        return self._job.id

    @property
    def record(self) -> StageRecord:
        return self._job.record

    @property
    def outcome(self) -> str:
        return self._job.record.outcome

    @property
    def cancelled(self) -> bool:
        return self._job.token.cancelled

    def cancel(self, reason: str = "cancelled") -> None:
        self._job.scheduler._cancel_job(self._job, reason)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[Any]:
        while True:
            item = await self.outputs.get()
            if item is _END:
                return
            yield item

    async def wait(self) -> StageRecord:
        await self.finished.wait()
        return self._job.record


class _Job:
    def __init__(
        self,
        scheduler: Scheduler,
        job_id: str,
        session_id: str,
        stage: str,
        resource: str,
        inputs: dict[str, Any],
        deadline: float,
        budget: float | None,
        seq: int,
        worker: Worker,
        pace: float | None = None,
        deadline_on: str = "end",
        expires: bool = False,
    ) -> None:
        self.scheduler = scheduler
        self.expires = expires
        self.pace = pace
        self.deadline_on = deadline_on
        self.id = job_id
        self.session_id = session_id
        self.resource = resource
        self.inputs = inputs
        self.seq = seq
        self.worker = worker
        self.token = CancelToken()
        self.gen: AsyncIterator[Any] | None = None
        self.running = False
        self.finished = False
        self.record = StageRecord(
            request_id=job_id,
            session_id=session_id,
            stage=stage,
            resource=resource,
            submitted=scheduler.clock.now(),
            deadline=deadline,
            budget=budget,
        )
        self.step_estimate = max(0.0, worker.estimate_step_seconds(inputs))
        self.first_estimate = max(0.0, worker.estimate_first_step_seconds(inputs))
        self.steps_estimate = worker.estimate_steps(inputs)
        self.handle = JobHandle(self)

    def remaining_estimate(self) -> float:
        started = self.record.first_output is not None
        if self.deadline_on == "first_output" or (self.pace is not None and started):
            # Judged one output at a time: what matters is the next step.
            return self.step_estimate if started else self.first_estimate
        if self.steps_estimate is None:
            return self.step_estimate if started else self.first_estimate
        if not started:
            return self.first_estimate + max(0, self.steps_estimate - 1) * self.step_estimate
        return max(1, self.steps_estimate - self.record.steps) * self.step_estimate

    def effective_deadline(self) -> float:
        """Deadline of the next step.

        Before the first output it is the submitted deadline. For a paced
        stream (one token every ``pace`` seconds, say) it then advances by
        ``pace`` per step so the stream keeps up with playback.
        """
        first = self.record.first_output
        if self.pace is None or first is None:
            return self.record.deadline
        return first + self.record.steps * self.pace

    def key(self, order: Order) -> float:
        if order == "fifo":
            return float(self.seq)
        # Least slack first. ``now`` is the same for every candidate, so the
        # deadline minus remaining work orders them correctly.
        return self.effective_deadline() - self.remaining_estimate()


class _Resource:
    def __init__(self, name: str, workers: list[Worker]) -> None:
        self.name = name
        self.workers = workers
        self.slots = max((w.slots for w in workers), default=1)
        self.stuck = 0  # slots held by a step that has timed out
        self.jobs: list[_Job] = []
        self.wake = asyncio.Event()
        self.tasks: list[asyncio.Task[None]] = []

    def live_jobs(self) -> list[_Job]:
        return [j for j in self.jobs if not j.finished]


class Scheduler:
    def __init__(
        self,
        workers: Iterable[Worker],
        clock: Clock | None = None,
        trace: Trace | None = None,
        order: Order = "slack",
        admission: bool = True,
        honor_cancel: bool = True,
        own_workers: bool = True,
    ) -> None:
        self.own_workers = own_workers  # load models on start and release them on stop
        self.clock = clock or Clock()
        self.trace = trace or Trace()
        self.order: Order = order
        self.admission = admission
        self.honor_cancel = honor_cancel
        self.resources: dict[str, _Resource] = {}
        for w in workers:
            self.resources.setdefault(w.name, _Resource(w.name, [])).workers.append(w)
        for r in self.resources.values():
            r.slots = max(w.slots for w in r.workers)
        self._seq = itertools.count()
        self._started = False
        self.trace.meta.setdefault("scheduler", {}).update(
            {"order": order, "admission": admission, "honor_cancel": honor_cancel}
        )

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for r in self.resources.values():
            for w in r.workers if self.own_workers else ():
                await w.warmup()
            for slot in range(r.slots):
                r.tasks.append(asyncio.create_task(self._run_slot(r), name=f"{r.name}[{slot}]"))

    async def stop(self) -> None:
        for r in self.resources.values():
            for j in r.live_jobs():
                self._finish(j, "cancelled")
            for t in r.tasks:
                t.cancel()
            for t in r.tasks:
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
            r.tasks.clear()
            for w in r.workers if self.own_workers else ():
                await w.close()
        self._started = False

    async def __aenter__(self) -> Scheduler:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- submission ----------------------------------------------------------

    def submit(
        self,
        session_id: str,
        stage: str,
        resource: str,
        inputs: dict[str, Any],
        deadline: float,
        budget: float | None = None,
        request_id: str | None = None,
        pace: float | None = None,
        deadline_on: Literal["end", "first_output"] = "end",
        droppable: bool = True,
        expires: bool = False,
    ) -> JobHandle:
        """Queue work.

        ``deadline`` is absolute on the scheduler clock. With
        ``deadline_on="first_output"`` the deadline is met when the first
        output arrives in time (a streaming stage such as a language model);
        ``pace`` then sets how often later steps are due. Admission never
        refuses a job with ``droppable=False``: better late than missing.
        A job that ``expires`` is worth nothing once late, so it is dropped if it
        can no longer make its deadline when its turn comes.
        """
        if resource not in self.resources:
            raise KeyError(f"no worker for resource {resource!r}")
        res = self.resources[resource]
        seq = next(self._seq)
        job_id = request_id or f"{session_id}/{stage}/{seq}"
        job = _Job(
            self,
            job_id,
            session_id,
            stage,
            resource,
            {**inputs, "deadline": deadline},
            deadline,
            budget,
            seq,
            res.workers[0],
            pace=pace,
            deadline_on=deadline_on,
            expires=expires and self.admission,
        )
        if pace is not None:
            job.record.detail["pace"] = pace
        job.record.detail["deadline_on"] = deadline_on
        self.trace.add_record(job.record)
        res.jobs.append(job)
        if res.stuck >= res.slots:
            self._fail(job, f"{resource} is not responding")
            return job.handle
        if self.admission and droppable and self.order == "slack":
            now = self.clock.now()
            ahead = sum(
                j.remaining_estimate()
                for j in res.live_jobs()
                if j is not job and j.key(self.order) <= job.key(self.order)
            )
            ahead /= res.slots  # slots drain the queue side by side
            estimate = job.remaining_estimate()
            job.record.detail["admission"] = {"ahead_s": ahead, "estimate_s": estimate}
            if now + ahead + estimate > deadline:
                self._finish(job, "rejected")
                return job.handle
        res.wake.set()
        return job.handle

    def cancel_session(self, session_id: str, reason: str = "cancelled") -> int:
        """Cancel every live job of a session. Returns how many were touched."""
        n = 0
        for r in self.resources.values():
            for j in r.live_jobs():
                if j.session_id == session_id:
                    self._cancel_job(j, reason)
                    n += 1
        return n

    def queue_depth(self, resource: str) -> int:
        return len(self.resources[resource].live_jobs())

    # -- internals -----------------------------------------------------------

    def _cancel_job(self, job: _Job, reason: str) -> None:
        if job.finished:
            return
        now = self.clock.now()
        job.record.detail.setdefault("cancel_requested", now)
        job.record.detail.setdefault("cancel_reason", reason)
        if not self.honor_cancel:
            job.record.detail["cancel_ignored"] = True
            return
        job.token.cancel(reason)
        if not job.running:
            # Queued: nothing is executing, finish it now.
            self._finish(job, "cancelled")
        # Running: the runner finishes it when the current step returns.

    def _finish(self, job: _Job, outcome: str) -> None:
        if job.finished:
            return
        job.finished = True
        now = self.clock.now()
        job.record.finish(now, outcome)  # type: ignore[arg-type]
        if outcome == "done" and job.deadline_on == "first_output":
            first = job.record.first_output if job.record.first_output is not None else now
            job.record.met = first <= job.record.deadline
        if "cancel_requested" in job.record.detail and outcome == "cancelled":
            job.record.detail["cancel_latency"] = now - job.record.detail["cancel_requested"]
        res = self.resources[job.resource]
        if job in res.jobs:
            res.jobs.remove(job)
        job.handle.outputs.put_nowait(_END)
        job.handle.answered.set()
        job.handle.finished.set()
        if job.gen is not None and not job.running:
            aclose = getattr(job.gen, "aclose", None)
            if aclose is not None:
                task = asyncio.ensure_future(aclose())
                task.add_done_callback(_swallow)

    def _fail(self, job: _Job, error: str) -> None:
        job.record.detail["error"] = error
        self._finish(job, "failed")

    def _pick(self, res: _Resource) -> _Job | None:
        while True:
            candidates = [j for j in res.jobs if not j.finished and not j.running]
            if not candidates:
                return None
            job = min(candidates, key=lambda j: (j.key(self.order), j.seq))
            if job.token.cancelled and self.honor_cancel:
                self._finish(job, "cancelled")
                continue
            if job.expires and job.gen is None:
                # Under overload the latest jobs have the least slack. Running
                # them anyway would make every job behind them late as well.
                if self.clock.now() + job.remaining_estimate() > job.record.deadline:
                    job.record.detail["expired"] = True
                    self._finish(job, "rejected")
                    continue
            return job

    async def _run_slot(self, res: _Resource) -> None:
        last: _Job | None = None
        while True:
            job = self._pick(res)
            if job is None:
                res.wake.clear()
                await res.wake.wait()
                continue
            if last is not None and last is not job and not last.finished and res.slots == 1:
                last.record.preemptions += 1
            last = job
            await self._step(job)

    async def _step(self, job: _Job) -> None:
        now = self.clock.now()
        job.running = True
        try:
            if job.gen is None:
                job.record.started = now
                job.gen = job.worker.run(job.inputs, job.token)
            step = asyncio.ensure_future(job.gen.__anext__())
            try:
                await asyncio.wait([step], timeout=job.worker.step_timeout_s)
                if not step.done():
                    await self._hung(job, step)
                    return
                out = step.result()
            except asyncio.CancelledError:  # the scheduler is stopping
                step.cancel()
                raise
            except StopAsyncIteration:
                job.running = False
                self._finish(job, "cancelled" if job.token.cancelled else "done")
                return
            except Exception as exc:  # noqa: BLE001 - worker failure is an outcome
                log.exception("worker %s failed on %s", job.resource, job.id)
                job.running = False
                self._fail(job, repr(exc))
                return
            t = self.clock.now()
            if job.record.first_output is not None and t > job.effective_deadline():
                job.record.detail["late_steps"] = job.record.detail.get("late_steps", 0) + 1
            job.record.steps += 1
            if job.record.first_output is None:
                job.record.first_output = t
            job.running = False
            if job.token.cancelled and self.honor_cancel:
                self._finish(job, "cancelled")
                return
            job.handle.outputs.put_nowait(out)
            job.handle.answered.set()
        finally:
            job.running = False

    async def _hung(self, job: _Job, step: asyncio.Future[Any]) -> None:
        """Give up on the job, but hold its slot: the model is still busy with it."""
        res = self.resources[job.resource]
        log.error("%s: no output from %s within the time limit", job.resource, job.id)
        self._fail(job, f"no output within {job.worker.step_timeout_s:g} s")
        res.stuck += 1
        try:
            if res.stuck >= res.slots:
                for waiting in [j for j in res.live_jobs() if not j.running]:
                    self._fail(waiting, f"{job.resource} is not responding")
            await asyncio.wait([step])
            _swallow(step)
            _swallow(await _settled(job.gen.aclose()))  # type: ignore[union-attr]
            log.warning("%s: responding again", job.resource)
        finally:
            res.stuck -= 1


async def _settled(work: Awaitable[Any]) -> asyncio.Future[Any]:
    """Wait for ``work`` to end, whether it succeeds or not."""
    task = asyncio.ensure_future(work)
    await asyncio.wait([task])
    return task


def _swallow(task: asyncio.Future[Any]) -> None:
    try:
        task.result()
    except (Exception, asyncio.CancelledError):  # noqa: BLE001
        pass
