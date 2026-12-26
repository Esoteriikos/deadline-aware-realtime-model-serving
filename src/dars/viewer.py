"""Latency viewer: where each millisecond of a session went.

``table`` prints one line per stage. ``render_html`` draws the same data as a
timeline in one self-contained file: per request, how long it waited, how
long until its first output, how long it kept streaming, and where its
deadline fell.
"""

from __future__ import annotations

from collections.abc import Iterable
from html import escape

from dars.trace import Event, StageRecord, Trace

PHASES = (("wait", "Waiting"), ("first", "To first output"), ("stream", "Streaming"))
ROW, LEFT, RIGHT, WIDTH, TOP = 26, 170, 90, 1100, 58
MARKED = {
    "speech_end": "speech ends",
    "first_audio": "first audio",
    "barge_in": "barge-in handled",
    "speech_start": "speech starts",
}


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


def phases_of(r: StageRecord, until: float) -> list[tuple[str, float, float]]:
    """Consecutive (phase, start, end) spans covering a request's life."""
    end = until if r.ended is None else r.ended
    started = end if r.started is None else r.started
    first = end if r.first_output is None else r.first_output
    spans = [("wait", r.submitted, started), ("first", started, first), ("stream", first, end)]
    return [(name, a, b) for name, a, b in spans if b > a]


def _tick_step(span_ms: float) -> int:
    for step in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000):
        if span_ms / step <= 10:
            return step
    return 60000


def _timeline(records: list[StageRecord], events: list[Event]) -> str:
    times = [t for r in records for t in (r.submitted, r.ended, r.deadline) if t is not None]
    times += [e.t for e in events]
    t0, t1 = min(times), max(times)
    span = max(t1 - t0, 1e-3)
    height = TOP + ROW * len(records) + 26
    plot = WIDTH - LEFT - RIGHT

    def x(t: float) -> float:
        return LEFT + (t - t0) / span * plot

    out = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="Request timeline">']
    bottom = height - 22
    step = _tick_step(span * 1000)
    for k in range(int(span * 1000 // step) + 1):
        px = x(t0 + k * step / 1000)
        out.append(f'<line class="grid" x1="{px:.1f}" x2="{px:.1f}" y1="{TOP}" y2="{bottom}"/>')
        label = f"{k * step} ms" if k == 0 else str(k * step)
        out.append(f'<text class="axis" x="{px:.1f}" y="{height - 6}">{label}</text>')

    lane_end = [-1e9, -1e9, -1e9]  # event labels go on the first lane with room
    for e in events:
        if e.kind not in MARKED:
            continue
        px, name = x(e.t), MARKED[e.kind]
        lane = next((i for i, end in enumerate(lane_end) if px > end), 2)
        lane_end[lane] = px + 7 * len(name) + 8
        y = 14 + 15 * lane
        out.append(f'<line class="event" x1="{px:.1f}" x2="{px:.1f}" y1="{y - 9}" y2="{bottom}"/>')
        out.append(f'<text class="note" x="{px + 4:.1f}" y="{y}">{escape(name)}</text>')

    for i, r in enumerate(records):
        y = TOP + i * ROW
        name = escape(stage_name(r))
        out.append(f'<text class="row" x="{LEFT - 10}" y="{y + 17}">{name}</text>')
        for phase, a, b in phases_of(r, t1):
            width = max((b - a) / span * plot - 1, 1)
            out.append(
                f'<rect class="{phase}" x="{x(a):.1f}" y="{y + 6}" width="{width:.1f}" '
                f'height="14" rx="2"/>'
            )
        px = x(r.deadline)
        out.append(f'<line class="due" x1="{px:.1f}" x2="{px:.1f}" y1="{y + 2}" y2="{y + 24}"/>')
        result = result_of(r)
        out.append(
            f'<text class="result {result}" x="{WIDTH - RIGHT + 12}" y="{y + 17}">{result}</text>'
        )
        tip = " | ".join(f"{h} {c}" for h, c in zip(HEADER, _cells(r), strict=True))
        out.append(
            f'<rect class="hit" x="0" y="{y}" width="{WIDTH}" height="{ROW}" '
            f'data-tip="{escape(tip)}" tabindex="0"><title>{escape(tip)}</title></rect>'
        )
    out.append("</svg>")
    return "\n".join(out)


def _html_table(records: list[StageRecord]) -> str:
    head = "".join(f"<th>{h}</th>" for h in HEADER)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(c)}</td>" for c in _cells(r)) + "</tr>" for r in records
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


_STYLE = """
:root { color-scheme: light dark;
  --page: light-dark(#f9f9f9, #0b0b0b); --surface: light-dark(#ffffff, #191919);
  --ink: light-dark(#191919, #efefef); --muted: light-dark(#666666, #9c9c9c);
  --grid: light-dark(#e6e6e6, #333333);
  --wait: light-dark(#257de0, #338ced); --first: light-dark(#f47230, #e76624);
  --stream: light-dark(#00b894, #00a888); }
body { margin: 0; padding: 24px; background: var(--page); color: var(--ink);
  font: 14px/1.45 system-ui, sans-serif; }
h1 { font-size: 18px; margin: 0 0 4px; } h2 { font-size: 15px; margin: 0 0 8px; }
section { background: var(--surface); border-radius: 8px; padding: 16px; margin: 16px 0;
  overflow-x: auto; }
svg { display: block; width: 100%; min-width: 800px; } p { margin: 0; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 18px; margin: 10px 0 0; color: var(--ink); }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 2px;
  margin-right: 6px; vertical-align: -1px; }
.legend .tick { width: 2px; height: 14px; border-radius: 0; background: var(--ink); }
rect.wait, i.wait { fill: var(--wait); background: var(--wait); }
rect.first, i.first { fill: var(--first); background: var(--first); }
rect.stream, i.stream { fill: var(--stream); background: var(--stream); }
.grid { stroke: var(--grid); } .due { stroke: var(--ink); stroke-width: 2; }
.event { stroke: var(--muted); stroke-dasharray: 3 3; }
text { fill: var(--ink); font-size: 12px; } .axis, .note { fill: var(--muted); font-size: 11px; }
.axis { text-anchor: middle; } .row { text-anchor: end; } .missed, .failed { font-weight: 700; }
.hit { fill: transparent; } .hit:hover, .hit:focus { fill: var(--ink); fill-opacity: .06;
  outline: none; }
table { border-collapse: collapse; margin-top: 12px; font-variant-numeric: tabular-nums; }
th, td { padding: 3px 14px 3px 0; text-align: right; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; } th { color: var(--muted); font-weight: 500; }
summary { cursor: pointer; margin-top: 10px; color: var(--muted); }
#tip { position: fixed; display: none; pointer-events: none; background: var(--ink);
  color: var(--surface); padding: 6px 9px; border-radius: 5px; font-size: 12px; max-width: 280px; }
"""

_SCRIPT = """
const tip = document.getElementById('tip');
document.querySelectorAll('.hit').forEach(el => {
  el.querySelector('title').remove();
  el.addEventListener('pointermove', e => {
    tip.replaceChildren(...el.dataset.tip.split(' | ').map(line => {
      const d = document.createElement('div'); d.textContent = line; return d; }));
    tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 200) + 'px';
    tip.style.top = Math.min(e.clientY + 14, innerHeight - 150) + 'px';
  });
  el.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
});
"""


def render_html(trace: Trace, sessions: list[str] | None = None) -> str:
    """One self-contained page with a timeline and a table per session."""
    ids = sessions or list(dict.fromkeys(r.session_id for r in trace.records))
    legend = "".join(f'<span><i class="{k}"></i>{label}</span>' for k, label in PHASES)
    parts = []
    for sid in ids:
        part = trace.for_session(sid)
        if not part.records:
            continue
        part.records.sort(key=lambda r: r.submitted)
        missed = sum(r.met is False for r in part.records)
        parts.append(
            f"<section><h2>Session {escape(sid)}</h2>"
            f"<p>{len(part.records)} requests, {missed} missed or rejected</p>"
            f'<div class="legend">{legend}<span><i class="tick"></i>'
            f"Deadline (of the first output, for streams)</span></div>"
            f"{_timeline(part.records, part.events)}"
            f"<details><summary>Table</summary>{_html_table(part.records)}</details></section>"
        )
    settings = trace.meta.get("scheduler", {})
    subtitle = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in settings.items())
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width"><title>Session latency</title>'
        f"<style>{_STYLE}</style></head><body><h1>Session latency</h1>"
        f"<p>{escape(subtitle)}</p>{''.join(parts)}"
        f'<div id="tip"></div><script>{_SCRIPT}</script></body></html>'
    )
