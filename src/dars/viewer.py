"""Deadline viewer: what was on time, what was not, and why.

``table`` prints one line per request. The page in ``dars/ui`` shows the same
data on one screen. It comes in two forms: ``render_html`` writes a trace and
the page into one file, and ``make_server`` offers a list of traces.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import parse_qs, urlsplit

from dars.trace import StageRecord, Trace


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value * 1000:.0f}"


def result_of(r: StageRecord) -> str:
    if r.outcome == "done":
        return "met" if r.met else "missed"
    return r.outcome


def stage_name(r: StageRecord) -> str:
    return r.request_id.removeprefix(f"{r.session_id}/")


def _cells(r: StageRecord) -> list[str]:
    total = None if r.ended is None else r.ended - r.submitted
    return [
        stage_name(r),
        _ms(r.wait),
        _ms(r.time_to_first_output),
        _ms(total),
        _ms(r.deadline - r.submitted),
        str(r.steps),
        result_of(r),
    ]


HEADER = ["request", "wait ms", "first ms", "total ms", "deadline ms", "steps", "result"]


def table(records: Iterable[StageRecord]) -> str:
    rows = [HEADER, *(_cells(r) for r in records)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(HEADER))]
    last = len(HEADER) - 1
    return "\n".join(
        "  ".join(
            cell.ljust(widths[i]) if i in (0, last) else cell.rjust(widths[i])
            for i, cell in enumerate(row)
        ).rstrip()
        for row in rows
    )


def render_page(data: dict[str, Any]) -> str:
    """The viewer as one file. ``data`` holds a trace, or the names of traces to offer."""
    ui = files("dars") / "ui"
    page, css, js = (
        (ui / name).read_text(encoding="utf-8") for name in ("page.html", "app.css", "app.js")
    )

    def sha(text: str) -> str:
        return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"

    # Only this script and this style may run, and only this server may be asked.
    policy = (
        f"default-src 'none'; script-src {sha(js)}; style-src {sha(css)}; "
        "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'"
    )
    # "<" is escaped so that no name in a trace can end the script element.
    embedded = json.dumps(data).replace("<", "\\u003c")
    for slot, text in (("CSP", policy), ("CSS", css), ("JS", js), ("DATA", embedded)):
        page = page.replace(f"@@{slot}@@", text)
    return page


def render_html(trace: Trace, sessions: list[str] | None = None, name: str = "trace") -> str:
    """One self-contained page for ``trace``, or for some of its sessions."""
    if sessions:
        trace = Trace(
            records=[r for r in trace.records if r.session_id in sessions],
            events=[e for e in trace.events if e.session_id in sessions],
            meta=trace.meta,
        )
    return render_page({"trace": trace.to_dict(), "name": name})


def find_traces(paths: Iterable[str | Path]) -> dict[str, Path]:
    """Trace files by the name to show. A folder stands for the JSON files in it."""
    found: dict[str, Path] = {}
    for path in map(Path, paths):
        if not path.exists():
            raise FileNotFoundError(f"no such file or folder: {path}")
        for file in sorted(path.glob("*.json")) if path.is_dir() else [path]:
            found[file.name if file.name not in found else str(file)] = file
    return found


def make_server(paths: Iterable[str | Path] = (), port: int = 8791) -> ThreadingHTTPServer:
    """The viewer on 127.0.0.1. It serves the page and the listed traces, nothing else."""
    traces = find_traces(paths)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):  # another site's name pointed at us
                return self.answer(403, "This viewer only answers on 127.0.0.1.")
            url = urlsplit(self.path)
            if url.path == "/":
                return self.answer(200, render_page({"names": list(traces)}), "text/html")
            if url.path != "/trace":
                return self.answer(404, "Not found.")
            file = traces.get(parse_qs(url.query).get("name", [""])[0])
            if file is None:
                return self.answer(404, "This trace is not on the list.")
            try:
                return self.answer(200, file.read_text(encoding="utf-8"), "application/json")
            except (OSError, UnicodeDecodeError) as error:
                return self.answer(500, f"Cannot read it: {error.__class__.__name__}.")

        def answer(self, status: int, text: str, kind: str = "text/plain") -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


@contextmanager
def browser() -> Iterator[Any]:
    """Playwright's own Chromium, or an installed Edge or Chrome. Needs the ``browser`` extra."""
    from playwright.sync_api import Error, sync_playwright

    policy = asyncio.get_event_loop_policy()
    if sys.platform == "win32":  # the loop of enable_precise_timing cannot start programs
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    try:
        with sync_playwright() as playwright:
            for channel in (None, "msedge", "chrome"):
                try:
                    found = playwright.chromium.launch(channel=channel)
                    break
                except Error:
                    continue
            else:
                raise RuntimeError("no browser found; run: playwright install chromium")
            try:
                yield found
            finally:
                found.close()
    finally:
        asyncio.set_event_loop_policy(policy)


def save_picture(page: str, path: str | Path, view: str = "", width: int = 1280) -> None:
    """A PNG of an exported page, tall enough for every lane up to 1000 pixels.

    ``view`` is what follows ``#`` in the viewer's address.
    """
    height = 660
    with TemporaryDirectory() as folder, browser() as b:
        file = Path(folder) / "page.html"
        file.write_text(page, encoding="utf-8")
        tab = b.new_page(viewport={"width": width, "height": height})
        tab.goto(f"{file.as_uri()}#{view.removeprefix('#')}")
        tab.wait_for_selector("#main:not([hidden])")
        hidden = tab.eval_on_selector("#lanes", "e => e.scrollHeight - e.clientHeight")
        tab.set_viewport_size({"width": width, "height": min(height + hidden, 1000)})
        tab.screenshot(path=str(path))
