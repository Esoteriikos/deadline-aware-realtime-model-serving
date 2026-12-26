from __future__ import annotations

import json
import re
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from dars.cli import main
from dars.trace import StageRecord, Trace
from dars.viewer import find_traces, make_server, render_html, table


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


def test_table_lists_times_in_milliseconds():
    lines = table(make_trace().records).splitlines()
    assert lines[1].split() == ["t1/stt", "50", "200", "250", "300", "1", "met"]
    assert lines[2].endswith("missed") and lines[3].endswith("rejected")


def test_page_carries_the_trace_and_nothing_in_it_can_end_the_script():
    trace = make_trace()
    trace.records[0].detail["error"] = "</script><script>alert(1)</script>"
    page = render_html(trace, ["s1"])
    assert page.count("</script>") == 2 and "alert(1)" in page
    data = re.search(r'id="data">(.*?)</script>', page, re.S)[1]
    assert {r["session_id"] for r in json.loads(data)["trace"]["records"]} == {"s1"}
    assert not re.search(r'(src|href)="https?:', page), "it asks no other server for anything"


def get(url: str, **headers: str) -> tuple[int, str]:
    try:
        with urlopen(Request(url, headers=headers), timeout=5) as answer:
            return answer.status, answer.read().decode()
    except HTTPError as error:
        return error.code, error.read().decode()


def test_server_offers_the_listed_traces_only(tmp_path):
    make_trace().save(tmp_path / "a.json")
    (tmp_path / "notes.txt").write_text("private", encoding="utf-8")
    with make_server([tmp_path], port=0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert server.server_address[0] == "127.0.0.1"
        base = f"http://127.0.0.1:{server.server_port}"
        status, page = get(base)
        assert status == 200 and '"names": ["a.json"]' in page
        assert len(json.loads(get(f"{base}/trace?name=a.json")[1])["records"]) == 3
        assert get(f"{base}/trace?name=notes.txt")[0] == 404
        assert get(f"{base}/trace?name=../a.json")[0] == 404
        assert get(base, Host="elsewhere.example")[0] == 403
        server.shutdown()
    with pytest.raises(FileNotFoundError):
        find_traces([tmp_path / "missing.json"])


def test_view_command(tmp_path, capsys):
    path, page = tmp_path / "t.json", tmp_path / "t.html"
    make_trace().save(path)
    assert main(["view", str(path), "--session", "s1"]) == 0
    out = capsys.readouterr().out
    assert "session s1" in out and "session s2" not in out
    assert main(["view", str(path), "--html", str(page)]) == 0
    assert page.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
