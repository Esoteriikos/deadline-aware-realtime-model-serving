from html.parser import HTMLParser

from dars.cli import main
from dars.trace import StageRecord, Trace
from dars.viewer import phases_of, render_html, table


def make_trace() -> Trace:
    done = StageRecord("s1/t1/stt", "s1", "stt", "stt", submitted=1.0, deadline=1.3)
    done.started, done.first_output, done.steps = 1.05, 1.2, 1
    done.finish(1.25, "done")
    late = StageRecord("s1/t1/<llm>", "s1", "llm", "llm", submitted=1.25, deadline=1.4)
    late.started, late.first_output, late.steps = 1.3, 1.6, 9
    late.finish(1.9, "done")
    rejected = StageRecord("s2/t1/stt", "s2", "stt", "stt", submitted=2.0, deadline=2.1)
    rejected.finish(2.0, "rejected")
    trace = Trace(records=[done, late, rejected])
    trace.event(1.0, "s1", "speech_end")
    return trace


def test_phases_cover_the_whole_request_without_gaps():
    record = make_trace().records[0]
    assert phases_of(record, 9.0) == [
        ("wait", 1.0, 1.05),
        ("first", 1.05, 1.2),
        ("stream", 1.2, 1.25),
    ]


def test_unfinished_request_runs_to_the_end_of_the_trace():
    record = StageRecord("a/x", "a", "x", "x", submitted=1.0, deadline=2.0)
    assert phases_of(record, 3.0) == [("wait", 1.0, 3.0)]


def test_table_lists_times_in_milliseconds():
    lines = table(make_trace().records).splitlines()
    assert lines[1].split() == ["t1/stt", "50", "200", "250", "300", "1", "met"]
    assert lines[2].endswith("missed") and lines[3].endswith("rejected")


def test_html_has_one_section_per_session_and_escapes_names():
    page = render_html(make_trace())
    HTMLParser().feed(page)
    assert page.count("<section>") == 2
    assert "&lt;llm&gt;" in page and "<llm>" not in page
    assert render_html(make_trace(), ["s2"]).count("<section>") == 1


def test_view_command(tmp_path, capsys):
    path, page = tmp_path / "t.json", tmp_path / "t.html"
    make_trace().save(path)
    assert main(["view", str(path), "--session", "s1"]) == 0
    out = capsys.readouterr().out
    assert "session s1" in out and "session s2" not in out
    assert main(["view", str(path), "--html", str(page)]) == 0
    assert page.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
