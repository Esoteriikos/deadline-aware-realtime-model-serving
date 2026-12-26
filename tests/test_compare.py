"""The comparisons: how a row is computed, and short runs with doubles."""

from __future__ import annotations

import json

import pytest

from dars.audio import tone
from dars.compare import voice
from dars.compare.common import markdown, percentile, write_results
from dars.compare.recordings import conversation
from dars.recording import Replay
from dars.trace import Event
from tests.doubles import DoubleLLM, DoubleSTT, DoubleTTS


def ev(kind: str, turn: str, t: float = 0.0, **detail) -> Event:
    if kind == "turn_start":
        detail["deadline_ms"] = 1500.0
    return Event(t, "s", kind, {"turn": turn, **detail})


def test_a_turn_is_missed_when_audio_is_late_or_never_comes():
    r = Replay(
        events=[
            ev("turn_start", "met"),
            ev("first_audio", "met", from_turn_start_ms=400.0, met=True),
            ev("barge_in", "met", latency_ms=20.0),
            ev("turn_start", "late"),
            ev("first_audio", "late", from_turn_start_ms=2000.0, met=False),
            ev("playback_end", "late", gap_ms=30.0),
            ev("turn_start", "rejected"),
            ev("turn_start", "interrupted in time"),
            ev("barge_in", "interrupted in time", t=1.4, latency_ms=20.0),
            ev("turn_start", "interrupted after a long silence"),
            ev("barge_in", "interrupted after a long silence", t=1.9, latency_ms=40.0),
        ]
    )
    row = voice.summarize([r])
    assert row["turns"] == 4 and row["missed %"] == 75.0
    assert row["first audio p50 ms"] == 1200.0
    assert row["barge-in p50 ms"] == 20.0
    assert row["gap per turn ms"] == 30.0


def test_percentile_and_markdown():
    assert percentile([], 0.5) is None
    assert percentile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert percentile([0.0, 10.0], 0.95) == 9.5
    assert markdown([{"a": 1}], ["a", "b"]) == "| a | b |\n|---|---|\n| 1 | - |"


async def test_voice_comparison_runs_both_schedulers_on_the_same_turns():
    workers = [DoubleSTT(), DoubleLLM(step_seconds=0.07), DoubleTTS(step_seconds=0.01)]
    recording = conversation(tone(0.3), 2.2, tone(0.3))
    rows = await voice.compare(workers, [recording], [2], repeats=1, window_s=0.2)
    assert [r["scheduler"] for r in rows] == ["arrival order", "deadlines"]
    fifo, slack = rows
    assert fifo["turns"] == slack["turns"] == 4
    # In arrival order the second session waits out the first one's whole reply.
    assert slack["missed %"] == 0 < fifo["missed %"]
    # Interrupting stops the work at once, or lets the reply run to its end.
    assert slack["barge-in p95 ms"] < 200 < fifo["barge-in p95 ms"]


async def test_robot_comparison_pads_the_planner_and_covers_every_way_of_planning():
    pytest.importorskip("mujoco")
    from dars.compare import robot
    from dars.robot.expert import IKPlanner

    rows, episodes = await robot.compare(
        [IKPlanner(), IKPlanner()], [150], episodes=2, seconds=2.5, cameras=False
    )
    assert [r["planning"].split(",")[0] for r in rows] == ["one action per call", *["chunks"] * 2]
    assert all(145 <= r["measured p50 ms"] < 260 for r in rows)
    assert rows[2]["held %"] == 0 < rows[0]["held %"]
    assert sorted(e["seed"] for e in episodes) == [0, 0, 0, 1, 1, 1]


def test_results_file_describes_the_run(tmp_path):
    path = tmp_path / "out" / "r.json"
    write_results(path, [{"a": 1}], note="x")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["rows"] == [{"a": 1}] and data["note"] == "x"
    assert {"commit", "command", "gpus", "versions"} <= data["run"].keys()
