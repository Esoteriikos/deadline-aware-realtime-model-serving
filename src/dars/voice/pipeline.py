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
    tts   200   first audio chunk of each sentence; later chunks are paced

``deadline_ms`` is the turn budget: speech end to first audio.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from dars.audio import SpeechDetector
from dars.gateway import Handler, Session
from dars.protocol import INPUT_SAMPLE_RATE
from dars.scheduler import JobHandle

SYSTEM_PROMPT = (
    "You are a spoken assistant. Reply in one or two short, plain sentences. No lists, no markdown."
)
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")
FRAME_S = 0.02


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
        self.text_hint = opts.get("text_hint")
        self.history: list[dict[str, str]] = []
        self.turn = 0
        self.turn_task: asyncio.Task[None] | None = None
        self.turn_active = False
        self.last_audio_sent: float | None = None
        self.frame_bytes = int(FRAME_S * self.rate) * 2
        self._pending = bytearray()
        self._speech_end_wall: float | None = None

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
                self._speech_end_wall = self.session.clock.now()
                await self.session.event("speech_end", audio_t=self.detector.speech_end_t)
                await self._start_turn(pcm=self.detector.take())

    async def on_end(self) -> None:
        if self.detector.force_end():
            self._speech_end_wall = self.session.clock.now()
            await self.session.event("speech_end", audio_t=self.detector.speech_end_t, forced=True)
            await self._start_turn(pcm=self.detector.take())

    async def on_text(self, text: str) -> None:
        if self.turn_active:
            await self._barge_in("text")
        self._speech_end_wall = self.session.clock.now()
        await self._start_turn(text=text)

    async def on_cancel(self) -> None:
        if self.turn_active:
            await self._barge_in("cancel_frame")

    async def close(self) -> None:
        self.turn += 1
        await super().close()
        if self.turn_task is not None:
            self.turn_task.cancel()

    # -- barge-in -----------------------------------------------------------

    async def _speech_started(self) -> None:
        await self.session.event("speech_start", audio_t=self.detector.speech_start_t)
        if self.turn_active:
            await self._barge_in("speech")

    async def _barge_in(self, cause: str) -> None:
        t0 = self.session.clock.now()
        self.turn += 1  # output loops stop sending once the turn changes
        n = self.session.scheduler.cancel_session(self.session.id, "barge-in")
        if self.turn_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self.turn_task), timeout=5.0)
            except (TimeoutError, asyncio.CancelledError):
                pass
        t1 = self.session.clock.now()
        audio_after = 0.0
        if self.last_audio_sent is not None and self.last_audio_sent > t0:
            audio_after = self.last_audio_sent - t0
        await self.session.event(
            "barge_in",
            cause=cause,
            jobs_cancelled=n,
            latency_ms=(t1 - t0) * 1000.0,
            audio_after_ms=audio_after * 1000.0,
        )

    # -- turns --------------------------------------------------------------

    async def _start_turn(self, pcm: bytes | None = None, text: str | None = None) -> None:
        self.turn += 1
        self.turn_task = asyncio.create_task(self._run_turn(self.turn, pcm, text))

    def _live(self, turn: int) -> bool:
        return self.turn == turn and not self.session.closed

    async def _run_turn(self, turn: int, pcm: bytes | None, text: str | None) -> None:
        s = self.session
        self.turn_active = True
        self.last_audio_sent = None
        turn_id = f"{s.id}/t{turn}"
        t_start = s.clock.now()
        records = []
        try:
            await s.event("turn_start", turn=turn_id, input="audio" if pcm is not None else "text")
            if pcm is not None:
                stt = s.submit(
                    "stt",
                    "stt",
                    {"pcm": pcm, "sample_rate": self.rate, "text_hint": self.text_hint},
                    s.budget("stt", 300),
                    request_id=f"{turn_id}/stt",
                )
                parts: list[str] = []
                async for seg in stt:
                    if not self._live(turn):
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
                records.append(rec)
                await s.send_record(rec)
                if not self._live(turn) or rec.outcome != "done":
                    await s.send({"type": "done", "request": turn_id, "cancelled": True})
                    return
                text = " ".join(p for p in parts if p)
                await s.send({"type": "transcript", "text": text, "request": stt.id, "final": True})
            assert text is not None
            if not text.strip():
                await s.send(
                    {"type": "done", "request": turn_id, "cancelled": False, "empty": True}
                )
                return

            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history]
            messages.append({"role": "user", "content": text})
            llm = s.submit(
                "llm",
                "llm",
                {"messages": messages, "max_tokens": self.max_tokens},
                s.budget("llm", 500),
                request_id=f"{turn_id}/llm",
                pace=self.llm_pace_s,
                deadline_on="first_output",
            )
            sentences: asyncio.Queue[JobHandle | None] = asyncio.Queue()
            pump = asyncio.create_task(self._pump_audio(turn, turn_id, t_start, sentences, records))
            reply = ""
            buffer = ""
            n_sent = 0
            async for token in llm:
                if not self._live(turn):
                    break
                token = str(token)
                reply += token
                buffer += token
                await s.send({"type": "token", "text": token, "request": llm.id})
                cut = _sentence_cut(buffer)
                if cut is not None:
                    sentence, buffer = buffer[:cut].strip(), buffer[cut:]
                    if sentence:
                        sentences.put_nowait(self._submit_tts(turn_id, n_sent, sentence))
                        n_sent += 1
            rec = await llm.wait()
            records.append(rec)
            await s.send_record(rec)
            if self._live(turn) and buffer.strip() and rec.outcome == "done":
                sentences.put_nowait(self._submit_tts(turn_id, n_sent, buffer.strip()))
                n_sent += 1
            sentences.put_nowait(None)
            await pump
            if self._live(turn) and rec.outcome == "done":
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content": reply.strip()})
                await s.send({"type": "done", "request": turn_id, "cancelled": False})
            else:
                await s.send({"type": "done", "request": turn_id, "cancelled": True})
        finally:
            if self.turn == turn:
                self.turn_active = False

    def _submit_tts(self, turn_id: str, index: int, sentence: str) -> JobHandle:
        return self.session.submit(
            "tts",
            "tts",
            {"text": sentence},
            self.session.budget("tts", 200),
            request_id=f"{turn_id}/tts{index}",
            pace=0.2,
            deadline_on="first_output",
        )

    async def _pump_audio(
        self,
        turn: int,
        turn_id: str,
        t_start: float,
        sentences: asyncio.Queue[JobHandle | None],
        records: list[Any],
    ) -> None:
        s = self.session
        first_audio_sent = False
        while True:
            handle = await sentences.get()
            if handle is None:
                return
            started = False
            async for chunk in handle:
                if not self._live(turn):
                    break
                if not started:
                    started = True
                    await s.send({"type": "audio_start", "request": handle.id})
                await s.send_audio(chunk)
                now = s.clock.now()
                self.last_audio_sent = now
                if not first_audio_sent:
                    first_audio_sent = True
                    from_turn = now - t_start
                    from_speech = (
                        now - self._speech_end_wall if self._speech_end_wall is not None else None
                    )
                    budget = s.options.deadline_ms / 1000.0
                    await s.event(
                        "first_audio",
                        turn=turn_id,
                        from_turn_start_ms=from_turn * 1000.0,
                        from_speech_end_ms=None if from_speech is None else from_speech * 1000.0,
                        deadline_ms=s.options.deadline_ms,
                        met=from_turn <= budget,
                    )
            rec = await handle.wait()
            records.append(rec)
            if started and self._live(turn):
                await s.send({"type": "audio_end", "request": handle.id})
            await s.send_record(rec)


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
