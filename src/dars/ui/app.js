'use strict';
const $ = id => document.getElementById(id);
const OUTCOMES = {  // what each one looks like, in the filter and in the timeline
  met: 'on time', late: 'late', refused: 'refused', expired: 'expired',
  cancelled: 'cancelled', failed: 'failed', running: 'unfinished',
};
const STAGES = ['turn', 'stt', 'llm', 'llm-small', 'tts', 'policy'];
const ROW = 12, ARM = 22, ARM_CM = 10, MIN_SPAN = 0.05;
const ROOMY = 8;  // up to this many lanes, each request keeps its row free until its deadline
let trace = null, jobs = [], arms = {}, queues = {}, view = {}, pinned = null, bars = [];

// -- small helpers -------------------------------------------------------------------
function el(name, props = {}, ...children) {
  const node = document.createElement(name);
  for (const [k, v] of Object.entries(props)) {
    if (k in node && typeof v !== 'string') node[k] = v; else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}
function svg(name, attrs = {}, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, typeof v === 'number' ? +v.toFixed(1) : v);
  }
  if (text !== undefined) node.textContent = text;
  return node;
}
const ms = s => s == null ? '–' : String(Math.round(s * 1000) || 0);
const sec = s => s.toFixed(2);
const shorten = (s, n) => s.length > n ? s.slice(0, n - 1) + '…' : s;
function percentile(values, q) {
  if (!values.length) return null;
  const xs = [...values].sort((a, b) => a - b), k = (xs.length - 1) * q, low = Math.floor(k);
  return xs[low] + (xs[Math.min(low + 1, xs.length - 1)] - xs[low]) * (k - low);
}

// -- reading a trace -----------------------------------------------------------------
function outcomeOf(r) {
  if (r.outcome === 'done') return r.met === false ? 'late' : 'met';
  if (r.outcome === 'rejected') return r.detail.expired ? 'expired' : 'refused';
  return r.outcome === 'pending' ? 'running' : r.outcome;
}
function reasonOf(r, outcome) {
  const d = r.detail;
  if (outcome === 'late') {
    const at = d.deadline_on === 'first_output' ? r.first_output : r.ended;
    const over = (at - r.deadline) * 1000;
    return over < 1 ? 'less than 1 ms after its deadline' : `${over.toFixed(0)} ms after its deadline`;
  }
  if (outcome === 'expired') return 'could no longer make its deadline when its turn came';
  if (outcome === 'refused') {
    const a = d.admission;
    if (!a) return 'could not make its deadline';
    const need = (a.ahead_s + a.estimate_s) * 1000, had = Math.max(0, r.deadline - r.submitted) * 1000;
    return `needed ${need.toFixed(0)} ms, had ${need - had < 1 ? 'just under that' : had.toFixed(0)}`;
  }
  if (outcome === 'cancelled') return d.cancel_reason || 'cancelled';
  if (outcome === 'failed') return d.error || 'failed';
  return '';
}
function load(data) {
  if (!data || !Array.isArray(data.records)) throw new Error('This file is not a trace.');
  const events = data.events || [];
  const all = data.records.map(r => {
    const outcome = outcomeOf(r);
    // The resource tells the small language model from the main one.
    return {...r, stage: r.resource || r.stage, outcome, why: reasonOf(r, outcome),
      name: r.request_id.startsWith(r.session_id + '/')
        ? r.request_id.slice(r.session_id.length + 1) : r.request_id};
  });
  const turns = {};
  for (const e of events) {
    const d = e.detail;
    if (e.kind === 'turn_start') {
      turns[d.turn] = {request_id: d.turn, session_id: e.session_id, stage: 'turn',
        name: d.turn.split('/').pop(), submitted: e.t, started: e.t, first_output: null,
        ended: null, deadline: e.t + d.deadline_ms / 1000, steps: 0, outcome: 'running',
        why: '', detail: {}};
    }
    const t = turns[d.turn];
    if (!t) continue;
    if (e.kind === 'first_audio') {
      t.first_output = e.t;
      t.outcome = d.met ? 'met' : 'late';
      if (!d.met) t.why = `first audio ${(d.from_turn_start_ms - d.deadline_ms).toFixed(0)} ms after its deadline`;
    } else if (e.kind === 'playback_end') t.ended = e.t;
    else if (e.kind === 'barge_in') {
      t.ended = e.t;
      t.interrupted = `interrupted by ${d.cause}, stopped in ${d.latency_ms.toFixed(0)} ms`;
      if (t.first_output == null) { t.outcome = 'cancelled'; t.why = t.interrupted; }
    }
  }
  all.push(...Object.values(turns));
  if (!all.length) throw new Error('This trace has no requests in it.');
  const times = all.flatMap(j => [j.submitted, j.ended]).filter(t => t != null);
  const t0 = Math.min(...times);
  let t1 = Math.max(...times);
  arms = {};
  for (const e of events) if (e.kind === 'arm') {
    arms[e.session_id] = {...e.detail, t: e.t - t0};
    t1 = Math.max(t1, e.t + e.detail.period_s * e.detail.error_m.length);
  }
  for (const j of all) {
    for (const k of ['submitted', 'started', 'first_output', 'ended', 'deadline']) {
      if (j[k] != null) j[k] -= t0;
    }
    j.end = j.ended ?? t1 - t0;
  }
  jobs = all.sort((a, b) => a.submitted - b.submitted);
  jobs.forEach((j, i) => { j.i = i; });
  for (const e of events) if (e.kind === 'fallback') {
    const j = jobs.find(x => x.request_id === `${e.detail.turn}/llm-small`);
    if (j) j.handed = {t: e.t - t0, text: `took over from llm (${e.detail.reason}), `
      + (e.detail.used ? 'answered first' : 'main model answered first')};
  }
  queues = {};
  for (const stage of stagesOf()) if (stage !== 'turn') queues[stage] = queueOf(stage);
  trace = {meta: data.meta || {}, span: Math.max(t1 - t0, MIN_SPAN)};
}
const stagesOf = () => [...new Set(jobs.map(j => j.stage))]
  .sort((a, b) => (STAGES.indexOf(a) + 99) % 99 - (STAGES.indexOf(b) + 99) % 99);
function sessionsOf() {  // robot-2 before robot-10, and whatever came first on top
  const ids = [...new Set(jobs.map(j => j.session_id))], kind = id => id.replace(/\d+$/, '');
  const kinds = [...new Set(ids.map(kind))];
  return ids.sort((a, b) => kinds.indexOf(kind(a)) - kinds.indexOf(kind(b))
    || a.localeCompare(b, undefined, {numeric: true}));
}
function queueOf(stage) {
  const steps = [];
  for (const j of jobs) if (j.stage === stage) {
    const left = j.started ?? j.end;
    if (left > j.submitted) steps.push([j.submitted, 1], [left, -1]);
  }
  steps.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let depth = 0;
  return steps.map(([t, d]) => [t, depth += d]);
}

// -- the view, kept in the address ---------------------------------------------------
function defaults() {
  return {session: '', from: 0, to: trace.span,
    stages: new Set(stagesOf()), outcomes: new Set(Object.keys(OUTCOMES))};
}
function readAddress() {
  view = defaults();
  const q = new URLSearchParams(location.hash.slice(1));
  if (jobs.some(j => j.session_id === q.get('session'))) view.session = q.get('session');
  for (const key of ['stages', 'outcomes']) if (q.has(key)) {
    const wanted = q.get(key).split(',').filter(x => view[key].has(x));
    view[key] = new Set(wanted);
  }
  setRange(parseFloat(q.get('from') ?? 0), parseFloat(q.get('to') ?? trace.span));
}
function writeAddress() {
  const base = defaults(), q = new URLSearchParams();
  if ($('pick').value) q.set('trace', $('pick').value);
  if (view.session) q.set('session', view.session);
  for (const key of ['stages', 'outcomes']) {
    if (view[key].size < base[key].size) q.set(key, [...view[key]].join(','));
  }
  if (view.from > 0) q.set('from', view.from.toFixed(2));
  if (view.to < trace.span) q.set('to', view.to.toFixed(2));
  history.replaceState(null, '', '#' + q);
}
function setRange(from, to) {
  if (!Number.isFinite(from)) from = 0;
  if (!Number.isFinite(to)) to = trace.span;
  const width = Math.min(Math.max(to - from, MIN_SPAN), trace.span);
  view.from = Math.min(Math.max(from, 0), trace.span - width);
  view.to = view.from + width;
}
const inView = j => (!view.session || j.session_id === view.session)
  && view.stages.has(j.stage) && j.end >= view.from && j.submitted <= view.to;

// -- drawing -------------------------------------------------------------------------
function draw() {
  const reach = jobs.filter(inView), shown = reach.filter(j => view.outcomes.has(j.outcome));
  drawVerdict(shown);
  drawFilters(reach);
  drawLanes(shown);
  drawLatency(shown);
  drawIncidents(shown);
  writeAddress();
}
function drawVerdict(shown) {
  // A turn is judged by itself; its stages would count it twice.
  const unit = shown.some(j => j.stage === 'turn') ? 'turn'
    : shown.length && shown.every(j => j.stage === 'policy') ? 'plan' : 'request';
  const judged = shown.filter(j => (unit === 'turn') === (j.stage === 'turn'));
  const count = o => judged.filter(j => j.outcome === o).length;
  const total = judged.length, parts = ['late', 'refused', 'expired', 'failed', 'cancelled', 'running']
    .filter(count).map(o => `${count(o)} ${OUTCOMES[o]}`);
  $('arm-key').hidden = !Object.keys(arms).length;
  $('verdict').replaceChildren(el('strong', {}, `${count('met')} of ${total} ${unit}s on time`),
    parts.length ? ` · ${parts.join(' · ')}` : '');
}
function swatch(outcome) {
  const s = svg('svg', {viewBox: '0 0 16 12', class: 'swatch', 'aria-hidden': 'true'});
  s.style.width = '16px';
  drawMark(s, outcome, 1, outcome === 'refused' || outcome === 'expired' ? 8 : 13, 1, 10);
  return s;
}
function drawMark(parent, outcome, x, right, y, h) {
  const w = Math.max(right - x, 2);
  if (outcome === 'refused' || outcome === 'expired') {
    const cy = y + h / 2, r = outcome === 'refused' ? 3 : 2.5;
    if (outcome === 'expired') parent.append(svg('circle', {class: 'cross', cx: right, cy, r: 5}));
    parent.append(svg('path', {class: 'cross', d: `M${right - r},${cy - r}l${2 * r},${2 * r}m0,${-2 * r}l${-2 * r},${2 * r}`}));
  } else if (outcome === 'cancelled' || outcome === 'running') {
    parent.append(svg('rect', {class: outcome === 'running' ? 'open-end' : 'cancelled', x, y: y + 1, width: w, height: h - 2}));
  } else {
    parent.append(svg('rect', {class: outcome === 'met' ? 'ok' : outcome, x, y, width: w, height: h}));
    if (outcome === 'late') {
      for (let k = x + 3; k < right; k += 5) {
        parent.append(svg('line', {class: 'hatch', x1: Math.max(k - 3, x), x2: k, y1: y + h, y2: y}));
      }
    }
    if (outcome === 'failed') parent.append(svg('text', {class: 'x', x: right + 2, y: y + h - 1}, '!'));
  }
}
function drawFilters(reach) {
  const sessions = sessionsOf();
  $('session').replaceChildren(el('option', {value: ''}, `All ${sessions.length}`),
    ...sessions.map(s => el('option', {value: s}, s)));
  $('session').value = view.session;
  const box = (set, key, label, mark) => {
    const input = el('input', {type: 'checkbox', name: set, value: key, checked: view[set].has(key)});
    return el('label', {}, input, ...(mark ? [mark] : []), label);
  };
  const focused = document.activeElement?.name && [document.activeElement.name, document.activeElement.value];
  const fill = (id, items) => $(id).replaceChildren($(id).firstElementChild, ...items);
  fill('stages', stagesOf().map(s => box('stages', s, s)));
  fill('outcomes', Object.keys(OUTCOMES).filter(o => jobs.some(j => j.outcome === o)).map(o =>
    box('outcomes', o, `${OUTCOMES[o]} ${reach.filter(j => j.outcome === o).length}`, swatch(o))));
  if (focused) {
    [...document.querySelectorAll(`#filters input[type=checkbox]`)]
      .find(n => n.name === focused[0] && n.value === focused[1])?.focus();
  }
  $('from').value = view.from.toFixed(2);
  $('to').value = view.to.toFixed(2);
}
function layout(shown) {
  // One lane per session and stage; requests that overlap get rows of their own.
  const lanes = new Map();
  const roomy = new Set(shown.map(j => j.session_id + '\n' + j.stage)).size <= ROOMY;
  for (const j of shown) {
    const key = j.session_id + '\n' + j.stage;
    if (!lanes.has(key)) lanes.set(key, {session: j.session_id, stage: j.stage, rows: [], jobs: []});
    const lane = lanes.get(key);
    let row = lane.rows.findIndex(end => end <= j.submitted + 1e-6);
    if (row < 0) row = lane.rows.push(0) - 1;
    j.roomy = roomy && j.outcome !== 'refused';  // a refused one never raced its deadline
    lane.rows[row] = j.roomy ? Math.max(j.end, j.deadline) : j.end;
    j.row = row;
    lane.jobs.push(j);
  }
  const order = stagesOf(), first = sessionsOf();
  return [...lanes.values()].sort((a, b) =>
    first.indexOf(a.session) - first.indexOf(b.session) || order.indexOf(a.stage) - order.indexOf(b.stage));
}
function scale() {
  const width = Math.max($('lanes').clientWidth, 200), left = width < 600 ? 84 : 124;
  const k = (width - left - 14) / (view.to - view.from);
  return {width, left, x: t => left + (t - view.from) * k};
}
function grid(parent, sc, height, labels) {
  const span = view.to - view.from, room = (sc.width - sc.left) / 60;
  const step = [.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 60, 120, 300, 600, 3600].find(s => span / s <= room) || 7200;
  for (let n = Math.ceil(view.from / step); n * step <= view.to + 1e-9; n++) {
    const x = sc.x(n * step);
    if (labels) parent.append(svg('text', {class: 'm', x, y: 11, 'text-anchor': 'middle'}, `${+(n * step).toFixed(2)} s`));
    else parent.append(svg('line', {class: 'g', x1: x, x2: x, y1: 0, y2: height}));
  }
}
function drawLanes(shown) {
  const lanes = layout(shown), sc = scale(), root = svg('g'), scroll = $('lanes').scrollTop;
  bars = [];
  hideTip();
  let y = 2, last = null;
  for (const lane of lanes) {
    if (last !== null && lane.session !== last) root.append(svg('line', {class: 'sep', x1: 0, x2: sc.width, y1: y, y2: y}));
    const several = view.stages.size > 1 && stagesOf().length > 1;
    const label = several ? (lane.session !== last ? lane.session + ' ' : '') + lane.stage : lane.session;
    const text = svg('text', {x: 0, y: y + 12}, shorten(label, sc.left < 100 ? 13 : 20));
    text.append(svg('title', {}, `${lane.session} ${lane.stage}`));
    root.append(text);
    last = lane.session;
    const row = [];
    for (const j of lane.jobs) row.push(drawJob(root, sc, j, y + 2 + j.row * ROW));
    bars.push(row);
    y += 5 + lane.rows.length * ROW;
    if (arms[lane.session] && lane === lanes.findLast(l => l.session === lane.session)) {
      drawArm(root, sc, arms[lane.session], y);
      y += ARM + 5;
    }
  }
  const picture = svg('svg', {height: Math.max(y, 24), role: 'group', 'aria-label': `Timeline of ${shown.length} requests`});
  grid(picture, sc, y);
  picture.append(clip(sc, y), root);
  if (!shown.length) picture.append(svg('text', {class: 'm', x: sc.left, y: 16}, 'Nothing matches these filters.'));
  $('lanes').replaceChildren(picture);
  $('lanes').scrollTop = scroll;
  const axis = svg('svg', {height: 14, 'aria-hidden': 'true'});
  grid(axis, sc, 14, true);
  $('axis').replaceChildren(axis);
  const start = bars.flat().find(b => b.job.i === pinned) || bars[0]?.[0];
  if (start) start.setAttribute('tabindex', '0');
  drawQueues(sc);
}
function clip(sc, height) {
  const c = svg('clipPath', {id: 'plot'});
  c.append(svg('rect', {x: sc.left - 1, y: 0, width: sc.width - sc.left + 1, height: Math.max(height, 1)}));
  return c;
}
function drawJob(root, sc, j, y) {
  const own = j.roomy || (j.deadline <= j.end && j.outcome !== 'refused');  // no other request between it and its deadline
  const g = svg('g', {class: 'bar' + (own ? ' own' : '') + (j.i === pinned ? ' on' : ''), tabindex: '-1', role: 'button', 'clip-path': 'url(#plot)',
    'aria-label': `${j.session_id} ${j.name}, ${OUTCOMES[j.outcome]}${j.why ? ', ' + j.why : ''}, at ${sec(j.submitted)} s`});
  const h = ROW - 3, begin = j.started ?? j.end, first = j.first_output ?? j.end;
  const x0 = sc.x(j.submitted), xs = sc.x(begin), xf = sc.x(first), x1 = sc.x(j.end), due = sc.x(j.deadline);
  if (xs > x0) g.append(svg('line', {class: 'wait', x1: x0, x2: xs, y1: y + h / 2, y2: y + h / 2}));
  if (due > x1) g.append(svg('line', {class: 'slack', x1, x2: due, y1: y + h / 2, y2: y + h / 2}));
  if (j.outcome === 'met' || j.outcome === 'late') {
    if (x1 - xf > 1) g.append(svg('rect', {class: (j.outcome === 'met' ? 'ok' : 'late') + ' stream', x: xf, y, width: x1 - xf, height: h}));
    drawMark(g, j.outcome, xs, xf, y, h);
  } else drawMark(g, j.outcome, xs, x1, y, h);
  g.append(svg('line', {class: 'due', x1: due, x2: due, y1: y - 1, y2: y + h + 1}));
  if (j.handed) g.append(svg('text', {x: x1 + 3, y: y + h - 1}, '↪'));
  g.append(svg('rect', {class: 'hit', x: x0 - 1, y: y - 1, width: Math.max(x1 - x0 + 2, 9), height: h + 2}));
  g.job = j;
  root.append(g);
  return g;
}
function drawArm(root, sc, arm, y) {
  const g = svg('g', {'clip-path': 'url(#plot)'}), at = i => sc.x(arm.t + i * arm.period_s);
  const height = m => y + ARM - Math.min(m * 100 / ARM_CM, 1) * ARM, reach = height(arm.reach_m);
  for (let i = 0; i < arm.modes.length;) {
    let end = i;
    while (end < arm.modes.length && arm.modes[end] === arm.modes[i]) end++;
    if (arm.modes[i] !== 'run') g.append(svg('rect', {class: arm.modes[i], x: at(i), y, width: Math.max(at(end) - at(i), 1), height: ARM}));
    i = end;
  }
  g.append(svg('line', {class: 'reach', x1: sc.left, x2: sc.width, y1: reach, y2: reach}));
  g.append(svg('polyline', {class: 'err', points: arm.error_m.map((e, i) => `${at(i).toFixed(1)},${height(e).toFixed(1)}`).join(' ')}));
  const label = svg('text', {class: 'm', x: 0, y: y + 14}, sc.left < 100 ? 'error, cm' : `arm error 0–${ARM_CM} cm`);
  label.append(svg('title', {}, `Dotted line: ${arm.reach_m * 100} cm, on target. Grey: holding. Red: stopped.`));
  root.append(label, g);
}
function drawQueues(sc) {
  const H = 26, stages = Object.keys(queues).filter(s => view.stages.has(s));
  const root = svg('svg', {height: Math.max(stages.length * (H + 6), 1), role: 'img', 'aria-label': 'Requests waiting over time: '
    + stages.map(s => `${s} at most ${maxDepth(s)}`).join(', ')});
  grid(root, sc, stages.length * (H + 6));
  stages.forEach((stage, n) => {
    const y = n * (H + 6) + 2, top = Math.max(maxDepth(stage), 1), h = d => y + H - d / top * H;
    let d = `M${sc.left},${y + H}`, depth = 0;
    for (const [t, next] of queues[stage]) {
      if (t > view.to) break;
      const x = Math.max(sc.x(t), sc.left).toFixed(1);
      if (t >= view.from) d += `H${x}V${h(next).toFixed(1)}`; else d += `V${h(next).toFixed(1)}`;
      depth = next;
    }
    root.append(svg('path', {class: 'depth', d: `${d}H${sc.width - 14}V${y + H}Z`}),
      svg('text', {x: 0, y: y + 11}, stage), svg('text', {class: 'm', x: 0, y: y + 23}, `max ${maxDepth(stage)}`));
  });
  $('queue').replaceChildren(root);
}
const maxDepth = stage => Math.max(0, ...queues[stage].map(q => q[1]));
const depthAt = (stage, t) => queues[stage].findLast(q => q[0] <= t)?.[1] ?? 0;

function drawLatency(shown) {
  const head = el('tr', {}, el('th', {class: 'l', scope: 'col'}, 'stage'),
    ...['on time', 'wait p50', 'p95', 'first p50', 'p95', 'total p50', 'p95'].map(h => el('th', {scope: 'col'}, h)));
  const rows = stagesOf().filter(s => view.stages.has(s)).map(stage => {
    const js = shown.filter(j => j.stage === stage), done = js.filter(j => ['met', 'late'].includes(j.outcome) && j.ended != null);
    const pair = f => { const v = done.map(f).filter(x => x != null); return [ms(percentile(v, .5)), ms(percentile(v, .95))]; };
    const cells = [`${js.filter(j => j.outcome === 'met').length}/${js.length}`,
      ...pair(j => j.started - j.submitted), ...pair(j => j.first_output == null ? null : j.first_output - j.submitted), ...pair(j => j.ended - j.submitted)];
    return el('tr', {}, el('th', {class: 'l', scope: 'row'}, stage), ...cells.map(c => el('td', {}, c)));
  });
  $('latency').replaceChildren(el('thead', {}, head), el('tbody', {}, ...rows));
}
function drawIncidents(shown) {
  const list = shown.flatMap(j => {
    const out = [];
    if (!['met', 'running'].includes(j.outcome)) {
      const t = j.outcome === 'late' ? j.deadline : j.ended ?? j.submitted;
      out.push([t, j, OUTCOMES[j.outcome], j.why]);
    }
    if (j.interrupted && j.outcome !== 'cancelled') out.push([j.ended, j, 'interrupted', j.interrupted]);
    if (j.handed) out.push([j.handed.t, j, 'handed over', j.handed.text]);
    return out;
  }).sort((a, b) => a[0] - b[0]);
  $('log-n').textContent = `${list.length} in view`;
  const head = el('tr', {}, ...['s', 'request', 'what', 'why'].map((h, i) => el('th', {class: i ? 'l' : '', scope: 'col'}, h)));
  const rows = list.map(([t, j, what, why]) => el('tr', {'data-i': String(j.i), class: j.i === pinned ? 'on' : ''},
    el('td', {}, sec(t)), el('td', {class: 'l wrap'}, el('button', {type: 'button'}, `${j.session_id} ${j.name}`)),
    el('td', {class: 'l'}, what), el('td', {class: 'l wrap'}, why)));
  $('incidents').replaceChildren(el('thead', {}, head), el('tbody', {}, ...(rows.length ? rows
    : [el('tr', {}, el('td', {colspan: '4', class: 'l none'}, 'None in view.'))])));
}

// -- details -------------------------------------------------------------------------
function details(j) {
  const rows = [['outcome', OUTCOMES[j.outcome] + (j.why ? `: ${j.why}` : '')],
    ['submitted', `${sec(j.submitted)} s`],
    ['waited', j.started == null ? 'never started' : `${ms(j.started - j.submitted)} ms`],
    ['first output', j.first_output == null ? 'none' : `${ms(j.first_output - j.submitted)} ms`],
    ['total', j.ended == null ? 'unfinished' : `${ms(j.ended - j.submitted)} ms`],
    ['deadline', `${ms(j.deadline - j.submitted)} ms${j.detail.deadline_on === 'first_output' || j.stage === 'turn' ? ', for the first output' : ''}`]];
  if (j.interrupted) rows.push(['interrupted', j.interrupted]);
  if (j.handed) rows.push(['handed over', j.handed.text]);
  if (j.steps > 1) rows.push(['steps', String(j.steps)]);
  if (queues[j.stage]) rows.push(['queue', `${depthAt(j.stage, j.submitted)} waiting when it came`]);
  const arm = arms[j.session_id];
  if (arm) {
    const i = Math.round((j.end - arm.t) / arm.period_s);
    if (arm.error_m[i] != null) rows.push(['arm error', `${(arm.error_m[i] * 100).toFixed(1)} cm at the end of it (${arm.modes[i]})`]);
  }
  return [el('strong', {}, `${j.session_id} ${j.name}`), el('dl', {}, ...rows.flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, v)]))];
}
function showTip(bar) {
  const tip = $('tip'), box = bar.querySelector('.hit').getBoundingClientRect();
  tip.replaceChildren(...details(bar.job));
  tip.hidden = false;
  const size = tip.getBoundingClientRect();
  const left = Math.max(4, Math.min(Math.max(box.left, 4), innerWidth - size.width - 4));
  const below = box.bottom + 6 + size.height < innerHeight;
  tip.style.left = left + 'px';
  tip.style.top = Math.max(4, below ? box.bottom + 6 : box.top - size.height - 6) + 'px';
}
function hideTip() {
  const kept = bars.flat().find(b => b.job.i === pinned);
  if (kept) showTip(kept); else $('tip').hidden = true;
}
function pin(i) {
  pinned = pinned === i ? null : i;
  document.querySelectorAll('.bar').forEach(b => b.classList.toggle('on', b.job.i === pinned));
  document.querySelectorAll('#incidents tr[data-i]').forEach(r => r.classList.toggle('on', +r.dataset.i === pinned));
  hideTip();
}
function focusBar(bar) {
  document.querySelectorAll('.bar[tabindex="0"]').forEach(b => b.setAttribute('tabindex', '-1'));
  bar.setAttribute('tabindex', '0');
  bar.focus();
}
function move(bar, key) {
  const lane = bars.findIndex(row => row.includes(bar)), at = bars[lane].indexOf(bar);
  if (key === 'ArrowRight') return bars[lane][at + 1];
  if (key === 'ArrowLeft') return bars[lane][at - 1];
  if (key === 'Home') return bars[lane][0];
  if (key === 'End') return bars[lane].at(-1);
  const next = bars[lane + (key === 'ArrowDown' ? 1 : -1)];
  return next?.reduce((a, b) => Math.abs(b.job.submitted - bar.job.submitted) < Math.abs(a.job.submitted - bar.job.submitted) ? b : a);
}

// -- controls ------------------------------------------------------------------------
function zoom(factor, shift = 0) {
  const width = view.to - view.from, middle = (view.from + view.to) / 2 + shift * width;
  setRange(middle - width * factor / 2, middle + width * factor / 2);
  draw();
}
function wire() {
  const lanes = $('lanes');
  const over = e => e.target.closest?.('.bar');
  lanes.addEventListener('pointerover', e => { const b = over(e); if (b) showTip(b); });
  lanes.addEventListener('pointerout', e => { if (over(e)) hideTip(); });
  lanes.addEventListener('focusin', e => { const b = over(e); if (b) showTip(b); });
  lanes.addEventListener('focusout', hideTip);
  lanes.addEventListener('scroll', hideTip);
  lanes.addEventListener('click', e => { const b = over(e); if (b) { focusBar(b); pin(b.job.i); } });
  lanes.addEventListener('keydown', e => {
    const b = over(e);
    if (!b) return;
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pin(b.job.i); }
    else if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) {
      e.preventDefault();
      const next = move(b, e.key);
      if (next) focusBar(next);
    }
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && pinned != null) pin(pinned); });
  $('incidents').addEventListener('click', e => {
    const row = e.target.closest('tr[data-i]');
    if (!row) return;
    const i = +row.dataset.i;
    bars.flat().find(b => b.job.i === i)?.scrollIntoView({block: 'nearest'});
    pin(i);
  });
  $('session').addEventListener('change', e => { view.session = e.target.value; draw(); });
  $('filters').addEventListener('change', e => {
    if (e.target.type !== 'checkbox') return;
    const set = view[e.target.name];
    if (e.target.checked) set.add(e.target.value); else set.delete(e.target.value);
    draw();
  });
  $('filters').addEventListener('submit', e => e.preventDefault());
  const range = () => { setRange(parseFloat($('from').value), parseFloat($('to').value)); draw(); };
  $('from').addEventListener('change', range);
  $('to').addEventListener('change', range);
  $('closer').addEventListener('click', () => zoom(.5));
  $('wider').addEventListener('click', () => zoom(2));
  $('earlier').addEventListener('click', () => zoom(1, -.5));
  $('later').addEventListener('click', () => zoom(1, .5));
  $('reset').addEventListener('click', () => { view = defaults(); pinned = null; draw(); });
  $('file').addEventListener('change', async e => {
    const file = e.target.files[0];
    if (!file) return;
    $('pick').value = '';
    await open(() => file.text(), file.name);
    e.target.value = '';
  });
  $('pick').addEventListener('change', e => openListed(e.target.value));
  let width = innerWidth;
  addEventListener('resize', () => { if (trace && innerWidth !== width) { width = innerWidth; draw(); } });
}
function say(text, error = false) {
  $('status').textContent = text;
  $('status').className = error ? 'error' : '';
  $('status').hidden = !text;
  $('main').hidden = Boolean(text);
  if (text) { $('about').textContent = ''; $('tip').hidden = true; }
}
async function open(read, name, keepAddress = false) {
  say(`Reading ${name}…`);
  try {
    const text = await read(), firstLine = text.slice(0, text.indexOf('\n') + 1 || undefined);
    if (/^\s*\{"start":/.test(firstLine)) {
      throw new Error('This is a recording of what a client sent. It has no timings yet.\n'
        + `Replay it to get them: dars replay ${name} --trace trace.json`);
    }
    let data;
    try { data = JSON.parse(text); } catch { throw new Error('This file is not valid JSON.'); }
    load(data);
  } catch (error) {
    trace = null;
    say(`Could not open ${name}.\n${error.message}`, true);
    return;
  }
  pinned = null;
  if (!keepAddress) history.replaceState(null, '', '#');
  say('');
  const run = trace.meta.run || {};
  $('about').textContent = [name, trace.meta.about, run.date && `Recorded ${run.date.slice(0, 16).replace('T', ' ')} UTC`,
    run.gpus?.length ? run.gpus.join(', ') : run.runner || '', run.commit && `commit ${run.commit}`].filter(Boolean).join(' · ');
  readAddress();
  draw();
}
const openListed = (name, keep = false) => open(async () => {
  const answer = await fetch('trace?name=' + encodeURIComponent(name));
  if (!answer.ok) throw new Error((await answer.text()) || `The server answered ${answer.status}.`);
  return answer.text();
}, name, keep);

// -- start ---------------------------------------------------------------------------
wire();
const given = JSON.parse($('data').textContent);
if (given.trace) open(async () => JSON.stringify(given.trace), given.name || 'trace', true);
else if (given.names?.length) {
  $('pick-label').hidden = false;
  $('pick').replaceChildren(...given.names.map(n => el('option', {value: n}, n)));
  const wanted = new URLSearchParams(location.hash.slice(1)).get('trace');
  $('pick').value = given.names.includes(wanted) ? wanted : given.names[0];
  openListed($('pick').value, true);
} else say('No trace is open. Open one, or make one:\ndars robot --planner ik --robots 6 --trace trace.json');
