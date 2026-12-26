"""The viewer in a real browser, on a robot run made for the test."""

from __future__ import annotations

import json
import re
import threading

import pytest

from dars.cli import main
from dars.trace import StageRecord, Trace
from dars.viewer import browser, make_server

pytest.importorskip("playwright")
pytest.importorskip("mujoco")

NASTY = "<img src=x onerror=alert(1)>" + "long" * 60


def voice_trace() -> Trace:
    """Two turns: one handed to the small model and interrupted, one late."""
    trace = Trace()

    def stage(turn, name, resource, start, first, end, deadline, outcome="done", **detail):
        r = StageRecord(f"{NASTY}/{turn}/{name}", NASTY, name, resource, start, deadline)
        r.started, r.first_output = start + 0.01, first
        r.detail = {"deadline_on": "first_output", **detail}
        r.finish(end, outcome)
        if outcome == "done":
            r.met = first <= deadline
        trace.add_record(r)

    def event(t, kind, turn, **detail):
        trace.event(t, NASTY, kind, turn=f"{NASTY}/{turn}", **detail)

    event(0.0, "turn_start", "t1", deadline_ms=1500)
    stage("t1", "llm", "llm", 0.0, None, 0.5, 0.5, "cancelled", cancel_reason="other was first")
    event(0.45, "fallback", "t1", reason="late", used=True)
    stage("t1", "llm-small", "llm-small", 0.4, 0.45, 1.0, 0.5)
    event(0.7, "first_audio", "t1", from_turn_start_ms=700, deadline_ms=1500, met=True)
    event(1.2, "barge_in", "t1", cause="speech", latency_ms=20.0)
    event(1.3, "turn_start", "t2", deadline_ms=1500)
    stage("t2", "llm", "llm", 1.3, 2.9, 3.2, 1.8)
    event(3.1, "first_audio", "t2", from_turn_start_ms=1800, deadline_ms=1500, met=False)
    refused = StageRecord(f"{NASTY}/t2/stt", NASTY, "stt", "stt", 1.3, 1.6)
    refused.detail = {"admission": {"ahead_s": 0.2, "estimate_s": 0.1001}}
    refused.finish(1.3, "rejected")
    trace.add_record(refused)
    event(4.0, "playback_end", "t2", gap_ms=0)
    return trace


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    folder = tmp_path_factory.mktemp("traces")
    robot = folder / "robot.json"
    args = "robot --planner ik --robots 4 --seconds 4 --latency 600 --trace".split()
    assert main([*args, str(robot)]) == 0
    voice_trace().save(folder / "voice.json")
    (folder / "broken.json").write_text('{"records": [', encoding="utf-8")
    (folder / "empty.json").write_text('{"records": []}', encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def chromium(traces):  # recorded first: the browser keeps an event loop running
    with browser() as b:
        yield b


@pytest.fixture
def page(chromium, traces):
    with make_server([traces], port=0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        context = chromium.new_context(viewport={"width": 1280, "height": 800})
        tab = context.new_page()
        tab.problems, tab.requests = [], []
        tab.on("console", lambda m: tab.problems.append(m.text) if m.type == "error" else None)
        tab.on("pageerror", lambda e: tab.problems.append(str(e)))
        tab.on("request", lambda r: tab.requests.append(r.url))
        tab.base = f"http://127.0.0.1:{server.server_port}/"
        yield tab
        assert tab.problems == []
        assert all(u.startswith((tab.base, "data:")) for u in tab.requests)
        context.close()
        server.shutdown()


def count(page, selector: str) -> int:
    return page.locator(selector).count()


def test_robot_run_filters_details_and_link(page, traces):
    records = json.loads((traces / "robot.json").read_text(encoding="utf-8"))["records"]
    on_time = sum(r["met"] is True for r in records)
    page.goto(page.base + "#trace=robot.json")
    page.wait_for_selector(".bar")
    # The main question is answered at once, on one screen.
    assert page.inner_text("#verdict").startswith(f"{on_time} of {len(records)} plans on time")
    assert count(page, ".bar") == len(records)
    assert count(page, "polyline.err") == 4, "the arm's error, under each robot's plans"
    assert "max" in page.inner_text("#queue") and "policy" in page.inner_text("#latency")
    assert count(page, "#incidents tr[data-i]") == len(records) - on_time > 0
    assert page.evaluate("document.documentElement.scrollHeight <= innerHeight")
    assert "told where the target is" in page.inner_text("#about")
    # Filters change the timeline, the table and the address.
    page.select_option("#session", "robot-2")
    mine = [r for r in records if r["session_id"] == "robot-2"]
    assert count(page, ".bar") == len(mine)
    page.uncheck("#outcomes input[value=met]")
    assert count(page, ".bar") == sum(r["met"] is not True for r in mine)
    assert "session=robot-2" in page.url and "outcomes=" in page.url
    left = count(page, ".bar")
    page.reload()
    page.wait_for_selector("#main:not([hidden])")
    assert count(page, ".bar") == left, "the address leads back to the same view"
    page.click("#reset")
    for field in ("#from", "#to"):  # the number is not cut off
        assert page.eval_on_selector(field, "e => e.scrollWidth <= e.clientWidth")
    # Details by keyboard: they show on focus and stay after Enter.
    page.focus(".bar[tabindex='0']")
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    assert "robot-2" in page.inner_text("#tip") and "arm error" in page.inner_text("#tip")
    page.focus("#reset")
    assert page.is_visible("#tip")
    page.keyboard.press("Escape")
    assert not page.is_visible("#tip")
    page.click("#closer")
    assert float(page.input_value("#to")) - float(page.input_value("#from")) < 4


def test_voice_turns_fallback_and_hostile_names(page):
    page.goto(page.base + "#trace=voice.json")
    page.wait_for_selector(".bar")
    assert page.inner_text("#verdict").startswith("1 of 2 turns on time · 1 late")
    log = page.inner_text("#incidents")
    for text in (
        "took over from llm (late), answered first",
        "interrupted by speech, stopped in 20 ms",
        "other was first",
        "first audio 300 ms after its deadline",
        "1100 ms after its deadline",
        "needed 300 ms, had just under that",
    ):
        assert text in log
    assert count(page, "img") == 0, "names are text, never markup"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_opening_files_and_what_goes_wrong(page, traces, tmp_path):
    page.goto(page.base + "#trace=broken.json")
    page.wait_for_selector("#status.error")
    assert "not valid JSON" in page.inner_text("#status")
    page.select_option("#pick", "empty.json")
    page.wait_for_selector("#status:has-text('no requests')")
    recording = tmp_path / "talk.jsonl"
    recording.write_text('{"start": {"mode": "voice"}}\n{"t": 0}\n', encoding="utf-8")
    page.set_input_files("#file", recording)
    page.wait_for_selector("#status:has-text('dars replay')")
    page.set_input_files("#file", traces / "robot.json")
    page.wait_for_selector(".bar")
    assert page.inner_text("#about").startswith("robot.json")


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_phone_width_and_contrast(page, scheme):
    page.emulate_media(color_scheme=scheme)
    page.set_viewport_size({"width": 390, "height": 800})
    page.goto(page.base + "#trace=robot.json")
    page.wait_for_selector(".bar")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    ink = """name => { const d = document.createElement('i'); d.style.color = `var(--${name})`;
        document.body.append(d); const c = getComputedStyle(d).color; d.remove(); return c; }"""

    def light(name: str) -> float:
        rgb = [int(v) / 255 for v in re.findall(r"\d+", page.evaluate(ink, name))[:3]]
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    for name in ("ink", "muted", "accent", "bad"):
        a, b = sorted((light(name), light("page")), reverse=True)
        assert (a + 0.05) / (b + 0.05) >= 4.5, name
