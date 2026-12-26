"""The voice session: listen and speak at once, interruptible.

Audio frames arrive while a reply may still be streaming out. An energy
detector marks the start and end of the user's speech. Speech ending starts
a *turn*: speech-to-text, then the language model streaming tokens, which
are cut into sentences and sent to text-to-speech as soon as each sentence
is complete, so the first audio leaves before the model has finished
talking. Speech starting while a turn is in flight is a *barge-in*: every
job of the session is cancelled and the time until the last of them stopped
is recorded.

Stage budgets (milliseconds, from the start frame's ``budgets_ms``)::

    stt   300   whole transcript
    llm   500   first token; later tokens are paced (``llm_pace_ms``)
    tts   200   first audio of a sentence, or the end of the audio before it

``deadline_ms`` is the turn budget: speech end to first audio.

If the gateway also has an ``llm-small`` model, it answers when the main one
is about to miss its budget (see :mod:`dars.fallback`).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from dataclasses import dataclass, field

from websockets.exceptions import ConnectionClosed

from dars.audio import SpeechDetector
from dars.fallback import Reason, first_to_answer
from dars.gateway import Handler, Session
from dars.protocol import INPUT_SAMPLE_RATE
from dars.scheduler import JobHandle

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a spoken assistant. Reply in one or two short, plain sentences. No lists, no markdown."
)
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")
FRAME_S = 0.02  # input frame fed to the speech detector
SLICE_S = 0.1  # output audio is sent in pieces this long


@dataclass
class Playback:
    """One turn as the listener hears it."""

    turn_id: str = ""
    until: float = 0.0  # when the audio sent so far will have been played
    gap_s: float = 0.0  # silence heard because audio arrived late
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None

    async def wait(self, seconds: float) -> None:
        """Sleep, unless the turn is stopped first."""
        if seconds > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.stop.wait(), seconds)


class VoiceHandler(Handler):
    def __init__(self, session: Session) -> None:
        super().__init__(session)
        opts = session.options.options
        self.rate = INPUT_SAMPLE_RATE
        self.detector = SpeechDetector(
            rate=self.rate,
            threshold=float(opts.get("vad_threshold", 0.015)),
            end_silence_s=float(opts.get("end_silence_ms", 400)) / 1000.0,
        )
        self.max_tokens = int(opts.get("max_tokens", 48))
        self.llm_pace_s = float(opts.get("llm_pace_ms", 120)) / 1000.0
        self.history: list[dict[str, str]] = []
        self.turn = 0
        self.lead_s = float(opts.get("audio_lead_ms", 300)) / 1000.0
        self.fallback_margin_s = float(opts.get("fallback_margin_ms", 100)) / 1000.0
        self.playback: Playback | None = None  # the turn being spoken, if any
        self.tasks: set[asyncio.Task[None]] = set()
        self.reports: set[asyncio.Task[None]] = set()
        self.frame_bytes = int(FRAME_S * self.rate) * 2
        self._pending = bytearray()

    # -- input --------------------------------------------------------------

    async def on_audio(self, pcm: bytes) -> None:
        self._pending.extend(pcm)
        while len(self._pending) >= self.frame_bytes:
            frame = bytes(self._pending[: self.frame_bytes])
            del self._pending[: self.frame_bytes]
            result = self.detector.update(frame)
            if result == "start":
                await self._speech_started()
            elif result == "end":
                await self.session.event("speech_end", audio_t=self.detector.speech_end_t)
                await self._start_turn(pcm=self.detector.take())

    async def on_end(self) -> None:
        if self.detector.force_end():
            await self.session.event("speech_end", audio_t=self.detector.speech_end_t, forced=True)
            await self._start_turn(pcm=self.detector.take())

    async def on_text(self, text: str) -> None:
        if self.playback is not None:
            self._barge_in("text")
        await self._start_turn(text=text)

    async def on_cancel(self) -> None:
        if self.playback is not None:
            self._barge_in("cancel_frame")

    async def close(self) -> None:
        if self.playback is not None:
            self.playback.stop.set()
        await super().close()
        for task in self.tasks | self.reports:
            task.cancel()

    # -- barge-in -----------------------------------------------------------

    async def _speech_started(self) -> None:
        await self.session.event("speech_start", audio_t=self.detector.speech_start_t)
        if self.playback is not None:
            self._barge_in("speech")

    def _barge_in(self, cause: str) -> None:
        """Stop the current turn. Input keeps flowing while its work drains."""
        t0 = self.session.clock.now()
        old, self.playback = self.playback, None
        assert old is not None
        old.stop.set()
        cancelled = self.session.scheduler.cancel_session(self.session.id, "barge-in")
        report = asyncio.create_task(self._report_barge_in(cause, t0, old, cancelled))
        self.reports.add(report)
        report.add_done_callback(self.reports.discard)

    async def _report_barge_in(self, cause: str, t0: float, old: Playback, cancelled: int) -> None:
        if old.task is not None:
            await asyncio.wait([old.task])
        await self.session.event(
            "barge_in",
            turn=old.turn_id,
            cause=cause,
            jobs_cancelled=cancelled,
            latency_ms=(self.session.clock.now() - t0) * 1000.0,
            unplayed_ms=max(0.0, old.until - t0) * 1000.0,
        )

    # -- turns --------------------------------------------------------------

    async def _start_turn(self, pcm: bytes | None = None, text: str | None = None) -> None:
        self.turn += 1
        play = self.playback = Playback(turn_id=f"{self.session.id}/t{self.turn}")
        play.task = asyncio.create_task(self._run_turn(play, pcm, text))
        self.tasks.add(play.task)
        play.task.add_done_callback(self.tasks.discard)

    async def _run_turn(self, play: Playback, pcm: bytes | None, text: str | None):
        s = self.session
        turn_id = play.turn_id
        t_start = s.clock.now()
        try:
            await s.event(
                "turn_start",
                turn=turn_id,
                input="text" if pcm is None else "audio",
                deadline_ms=s.options.deadline_ms,
            )
            if pcm is not None:
                stt = s.submit(
                    "stt",
                    "stt",
                    {"pcm": pcm, "sample_rate": self.rate},
                    s.budget("stt", 300),
                    request_id=f"{turn_id}/stt",
                )
                parts: list[str] = []
                async for seg in stt:
                    if play.stop.is_set():
                        break
                    parts.append(str(seg.get("text", "")).strip())
                    await s.send(
                        {
                            "type": "transcript",
                            "text": " ".join(parts),
                            "request": stt.id,
                            "final": False,
                        }
                    )
                rec = await stt.wait()
                await s.send_record(rec)
                if play.stop.is_set() or rec.outcome != "done":
                    await self._done(play, rec.outcome)
                    return
                text = " ".join(p for p in parts if p)
                await s.send({"type": "transcript", "text": text, "request": stt.id, "final": True})
            assert text is not None
            if not text.strip():
                await self._done(play, "done", empty=True)
                return

            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history]
            messages.append({"role": "user", "content": text})
            llm = await self._answer(turn_id, messages)
            sentences: asyncio.Queue[JobHandle | None] = asyncio.Queue()
            pump = asyncio.create_task(self._pump_audio(play, turn_id, t_start, sentences))
            reply = ""
            buffer = ""
            n_sent = 0
            async for token in llm:
                if play.stop.is_set():
                    break
                token = str(token)
                reply += token
                buffer += token
                await s.send({"type": "token", "text": token, "request": llm.id})
                cut = _sentence_cut(buffer)
                if cut is not None:
                    sentence, buffer = buffer[:cut].strip(), buffer[cut:]
                    if sentence and not play.stop.is_set():
                        sentences.put_nowait(self._submit_tts(play, turn_id, n_sent, sentence))
                        n_sent += 1
            rec = await llm.wait()
            await s.send_record(rec)
            if not play.stop.is_set() and buffer.strip() and rec.outcome == "done":
                sentences.put_nowait(self._submit_tts(play, turn_id, n_sent, buffer.strip()))
                n_sent += 1
            sentences.put_nowait(None)
            await pump
            if not play.stop.is_set() and rec.outcome == "done":
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content": reply.strip()})
            await self._done(play, rec.outcome)
        except ConnectionClosed:
            pass
        except Exception:
            log.exception("turn %s failed", turn_id)
            with contextlib.suppress(ConnectionClosed):
                await self._done(play, "failed")
        finally:
            if self.playback is play:
                self.playback = None

    async def _done(self, play: Playback, outcome: str, **extra: bool) -> None:
        """End the turn for the client: ``done``, ``interrupted``, ``rejected`` or ``failed``."""
        if play.stop.is_set() or outcome == "cancelled":
            outcome = "interrupted"
        await self.session.send(
            {
                "type": "done",
                "request": play.turn_id,
                "cancelled": outcome != "done",
                "outcome": outcome,
                **extra,
            }
        )

    async def _answer(self, turn_id: str, messages: list[dict[str, str]]) -> JobHandle:
        """The language model job to stream from: the main one, or the small one if late."""
        s = self.session
        inputs = {"messages": messages, "max_tokens": self.max_tokens}
        deadline = s.clock.now() + s.budget("llm", 500)

        def submit(model: str, droppable: bool = True) -> JobHandle:
            return s.submit(
                "llm",
                model,
                inputs,
                deadline - s.clock.now(),
                request_id=f"{turn_id}/{model}",
                pace=self.llm_pace_s,
                deadline_on="first_output",
                droppable=droppable,
            )

        main = submit("llm")
        small = s.scheduler.resources.get("llm-small")
        if small is None:
            return main

        def start_small(reason: Reason) -> JobHandle:
            # After a crash there is no other answer, so a late one is still wanted.
            return submit("llm-small", droppable=reason != "failed")

        needs = small.workers[0].estimate_first_step_seconds(inputs) + self.fallback_margin_s
        answer = await first_to_answer(main, start_small, deadline - needs, s.clock)
        if answer.other is not None:
            used = answer.handle is not main
            await s.event("fallback", turn=turn_id, reason=answer.reason, used=used)
            report = asyncio.create_task(self._send_record_at_end(answer.other))
            self.reports.add(report)
            report.add_done_callback(self.reports.discard)
        return answer.handle

    async def _send_record_at_end(self, handle: JobHandle) -> None:
        record = await handle.wait()
        with contextlib.suppress(ConnectionClosed):
            await self.session.send_record(record)

    def _submit_tts(self, play: Playback, turn_id: str, index: int, sentence: str) -> JobHandle:
        # A later sentence is due when the audio before it has been played.
        already_covered = play.until - self.session.clock.now()
        return self.session.submit(
            "tts",
            "tts",
            {"text": sentence},
            max(self.session.budget("tts", 200), already_covered),
            request_id=f"{turn_id}/tts{index}",
            pace=0.2,
            deadline_on="first_output",
            droppable=False,  # a refused sentence would leave a hole in the reply
        )

    async def _pump_audio(
        self,
        play: Playback,
        turn_id: str,
        t_start: float,
        sentences: asyncio.Queue[JobHandle | None],
    ) -> None:
        """Send audio at the speed it is played, at most ``lead_s`` ahead.

        The turn lasts as long as the listener hears it, so speech that
        interrupts a reply is seen as an interruption even when the models
        finished long ago, and little audio is left over in the client.
        """
        s = self.session
        rate = s.output_sample_rate
        slice_bytes = int(rate * SLICE_S) * 2
        while (handle := await sentences.get()) is not None:
            started = False
            async for chunk in handle:
                for i in range(0, len(chunk), slice_bytes):
                    await play.wait(play.until - self.lead_s - s.clock.now())
                    if play.stop.is_set():
                        break
                    if not started:
                        started = True
                        await s.send({"type": "audio_start", "request": handle.id})
                    piece = chunk[i : i + slice_bytes]
                    await s.send_audio(piece)
                    now = s.clock.now()
                    if play.until == 0.0:
                        await self._first_audio(turn_id, t_start, now)
                    else:
                        play.gap_s += max(0.0, now - play.until)
                    play.until = max(now, play.until) + len(piece) / 2 / rate
                if play.stop.is_set():
                    break
            rec = await handle.wait()
            if started and not play.stop.is_set():
                await s.send({"type": "audio_end", "request": handle.id})
            await s.send_record(rec)
        await play.wait(play.until - s.clock.now())
        if not play.stop.is_set():
            await s.event("playback_end", turn=turn_id, gap_ms=play.gap_s * 1000.0)

    async def _first_audio(self, turn_id: str, t_start: float, now: float) -> None:
        elapsed_ms = (now - t_start) * 1000.0
        deadline_ms = self.session.options.deadline_ms
        await self.session.event(
            "first_audio",
            turn=turn_id,
            from_turn_start_ms=elapsed_ms,
            deadline_ms=deadline_ms,
            met=elapsed_ms <= deadline_ms,
        )


def _sentence_cut(text: str) -> int | None:
    """Index just past the first complete sentence, or None."""
    m = _SENTENCE_END.search(text)
    if m is None:
        # Long clause without punctuation: cut at a comma after enough words.
        if len(text.split()) >= 14:
            comma = text.rfind(",")
            if comma > 0:
                return comma + 1
        return None
    return m.end()
