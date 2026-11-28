/**
 * ops_history.js — the Ops metrics tab's history: rates, latencies, uptime and
 * the embed queue over a window, read from the samples the server keeps
 * (GET /admin/metrics/history and /admin/metrics/stores/{ns}/history).
 *
 * The server samples every counter every few seconds and answers with one list
 * per metric, a value per point; this file only draws them. Each chart has one
 * y axis and at most three lines of the same unit; a restart is a vertical
 * line, and no line crosses one.
 */

const opsHistory = {
  scope: 'engine',     // 'engine' | 'store'
  windowS: 3600,
  op: null,            // the operation whose latency is charted
  data: null,          // the last answer
  timer: null,         // the auto-refresh interval
};

const HISTORY_WINDOWS = [[900, '15 min'], [3600, '1 hour'], [6 * 3600, '6 hours'], [24 * 3600, '24 hours']];

// Three categorical slots, validated together on the card surface (#1c2030):
// lightness band, chroma, colour-blind and normal-vision separation, 3:1 contrast.
const SERIES_COLOURS = ['#338ced', '#e76624', '#00a888'];

const OP_LABELS = {
  get: 'Get', put: 'Put', delete: 'Delete', scan: 'Scan', query: 'Field query',
  search: 'Search', filtered_search: 'Filtered search', embed: 'Embed',
};
const OP_TIPS = {
  get: 'Reading one document or KV value by key.',
  put: 'Writing one document or KV value (returns once the WAL fsync covers it).',
  delete: 'Deleting one document or KV value.',
  scan: 'Reading one page of a range or prefix scan.',
  query: 'A field-index query (POST /stores/{ns}/query).',
  search: 'A semantic search: embedding the query, then both search passes.',
  filtered_search: 'A semantic search with a field filter.',
  embed: 'The vector worker embedding one queued document: the embedding call, quantisation and writing its vectors.',
};

// ── Formatting ───────────────────────────────────────────────────────────────

function fmtRate(v) {
  if (v == null) return '—';
  if (v === 0) return '0';
  if (v < 0.1) return v.toFixed(3);
  if (v < 10) return v.toFixed(2);
  if (v < 1000) return v.toFixed(1);
  return (v / 1000).toFixed(1) + 'k';
}
function fmtMs(v) {
  if (v == null) return '—';
  if (v < 1) return (v * 1000).toFixed(0) + ' µs';
  if (v < 100) return v.toFixed(2) + ' ms';
  if (v < 10000) return v.toFixed(0) + ' ms';
  return (v / 1000).toFixed(1) + ' s';
}
function fmtCount(v) { return v == null ? '—' : Math.round(v).toLocaleString(); }
function fmtBytesRate(v) { return v == null ? '—' : fmtBytes(Math.round(v)) + '/s'; }
function fmtPct(x) { return (x * 100).toFixed(x > 0.999 && x < 1 ? 2 : 1) + '%'; }

function lastValue(list) {
  for (let i = (list?.length ?? 0) - 1; i >= 0; i--) if (list[i] != null) return list[i];
  return null;
}

// ── Section skeleton ─────────────────────────────────────────────────────────

/** The history section of the Ops metrics tab: controls and empty containers. */
function renderOpsHistorySection() {
  const store = opsHistoryStore();
  if (!store && opsHistory.scope === 'store') opsHistory.scope = 'engine';
  const chip = (on, label, click, tip) =>
    `<button class="btn btn-sm ${on ? 'btn-primary' : 'btn-secondary'}" onclick="${click}"${tip ? ` title="${esc(tip)}"` : ''}>${label}</button>`;
  return `
    <div class="section">
      <div class="section-header"><span class="section-title">RATES AND LATENCY</span></div>
      <div class="ophist-controls">
        <div class="ophist-group">
          ${chip(opsHistory.scope === 'engine', 'Engine', "setOpsHistoryScope('engine')", 'Every store and the system namespaces together.')}
          ${store ? chip(opsHistory.scope === 'store', esc(store), "setOpsHistoryScope('store')", 'The store selected in the sidebar, its vector-index namespaces included.') : ''}
        </div>
        <div class="ophist-group">
          ${HISTORY_WINDOWS.map(([s, label]) => chip(opsHistory.windowS === s, label, `setOpsHistoryWindow(${s})`)).join('')}
        </div>
        <span class="text-muted ophist-note" id="ophist-updated"></span>
      </div>
      <div id="ophist-body"><div class="spinner"></div></div>
    </div>`;
}

/** The store the sidebar selects, if it is a user store (system namespaces have no history of their own). */
function opsHistoryStore() {
  const s = state.selectedStore;
  if (!s || state.selectedStoreType === 'system') return null;
  return s.namespace;
}

function setOpsHistoryScope(scope) {
  opsHistory.scope = scope;
  rerenderOpsHistorySection();
}
function setOpsHistoryWindow(s) {
  opsHistory.windowS = s;
  rerenderOpsHistorySection();
}
function setOpsHistoryOp(op) {
  opsHistory.op = op;
  if (opsHistory.data) drawOpsHistory(opsHistory.data);
}
function rerenderOpsHistorySection() {
  const el = document.getElementById('ophist-section');
  if (!el) return;
  el.innerHTML = renderOpsHistorySection();
  loadOpsHistory();
}

/** Load the history now, and every 10 s while the section is on screen. */
async function startOpsHistory() {
  if (opsHistory.timer) clearInterval(opsHistory.timer);
  opsHistory.timer = setInterval(() => {
    if (!document.getElementById('ophist-body')) {
      clearInterval(opsHistory.timer);
      opsHistory.timer = null;
      return;
    }
    // Hidden (another Admin sub-tab, or the browser tab in the background): skip.
    const body = document.getElementById('ophist-body');
    if (!document.hidden && body.offsetParent !== null) loadOpsHistory({ quiet: true });
  }, 10000);
  await loadOpsHistory();
}

async function loadOpsHistory({ quiet = false } = {}) {
  const body = document.getElementById('ophist-body');
  if (!body) return;
  if (!quiet) body.innerHTML = '<div class="spinner"></div>';
  const store = opsHistory.scope === 'store' ? opsHistoryStore() : null;
  try {
    const h = await Api.metricsHistory(store, opsHistory.windowS);
    opsHistory.data = h;
    drawOpsHistory(h);
  } catch (e) {
    body.innerHTML = `<div class="alert alert-error">Failed to load the metrics history: ${esc(e.message)}</div>`;
  }
}

// ── Drawing ──────────────────────────────────────────────────────────────────

function drawOpsHistory(h) {
  const body = document.getElementById('ophist-body');
  if (!body) return;
  const updated = document.getElementById('ophist-updated');
  if (updated) {
    updated.textContent = `Updated ${new Date(h.now_ms).toLocaleTimeString()} · a sample every ${h.sample_interval_ms / 1000} s · each point covers ${h.step_ms / 1000} s`;
  }
  const ops = Object.keys(h.operations ?? {});
  if (!opsHistory.op || !ops.includes(opsHistory.op)) {
    opsHistory.op = ['search', 'get', 'put', 'query', 'scan'].find(o => ops.includes(o)) ?? ops[0] ?? null;
  }
  const charts = historyCharts(h);
  body.innerHTML = `
    ${renderUptimeTiles(h)}
    ${renderOperationsTable(h)}
    ${h.at_ms.length < 2
      ? `<div class="text-muted ophist-empty">Not enough samples in this window yet. A sample is taken every
          ${h.sample_interval_ms / 1000} s; the charts fill in after two.</div>`
      : `<div class="ophist-grid">${charts.map((c, i) => `<div class="admin-card ophist-chart">
          <div class="admin-card-title"${c.tip ? ` title="${esc(c.tip)}"` : ''}>${esc(c.title)}</div>
          <div id="ophist-chart-${i}"></div></div>`).join('')}</div>`}`;
  if (h.at_ms.length >= 2) charts.forEach((c, i) => drawLineChart(document.getElementById(`ophist-chart-${i}`), h, c));
}

function renderUptimeTiles(h) {
  const upS = Math.max(0, Math.round((h.now_ms - h.started_at_ms) / 1000));
  const runs = h.runs ?? [];
  // Each run after the first in the window began with a restart.
  const restarts = Math.max(0, runs.length - 1);
  // Covered: each run from its first to its last sample, plus one interval for the last sample's own.
  const covered = runs.reduce((sum, r) => sum + (r.last_sample_ms - r.first_sample_ms) + h.sample_interval_ms, 0);
  const windowStart = h.now_ms - h.window_ms;
  const firstSample = runs.length ? runs[0].first_sample_ms : h.now_ms;
  // The share of the window since the first sample (the history may be younger than the window).
  const span = Math.max(h.sample_interval_ms, h.now_ms - Math.max(windowStart, firstSample));
  const up = Math.min(1, covered / span);
  const depth = lastValue(h.gauges?.vector_queue_depth);
  const tile = (label, value, sub, tip) => `<div class="ophist-tile" title="${esc(tip)}">
      <div class="ophist-tile-label">${label}</div><div class="ophist-tile-value">${value}</div>
      <div class="ophist-tile-sub">${sub}</div></div>`;
  return `<div class="ophist-tiles">
    ${tile('UP FOR', fmtUptime(upS), `since ${new Date(h.started_at_ms).toLocaleString()}`, 'Time since the server process started.')}
    ${tile('RESTARTS', String(restarts), `in the last ${windowLabel(h.window_ms)}`,
      'Restarts seen in the window, read from the samples: each run of the server writes its own, so a new run is a restart.')}
    ${tile('UP IN WINDOW', runs.length ? fmtPct(up) : '—', runs.length ? `since ${new Date(Math.max(windowStart, firstSample)).toLocaleTimeString()}` : 'no samples yet',
      'Share of the window the server was taking samples. A gap means it was down (or stalled) for that long.')}
    ${depth != null ? tile('EMBED QUEUE', fmtCount(depth), 'documents waiting now',
      'Documents queued for the vector worker to embed. It should drain to 0 once writes stop; see the charts below for how fast.') : ''}
  </div>`;
}

function windowLabel(ms) {
  return HISTORY_WINDOWS.find(([s]) => s * 1000 === ms)?.[1] ?? `${Math.round(ms / 60000)} min`;
}

function renderOperationsTable(h) {
  const ops = Object.entries(h.operations ?? {});
  if (!ops.length) {
    return `<div class="text-muted ophist-empty">No operations ran in this window.</div>`;
  }
  const coveredS = h.span_ms.reduce((a, b) => a + b, 0) / 1000;
  const rows = ops.map(([op, s]) => {
    const w = s.window ?? {};
    return `<tr class="${opsHistory.op === op ? 'ophist-row-on' : ''}" onclick="setOpsHistoryOp('${op}')" title="${esc(OP_TIPS[op] ?? '')} Click to chart its latency.">
      <td>${esc(OP_LABELS[op] ?? op)}</td>
      <td class="num">${fmtCount(w.count)}</td>
      <td class="num">${fmtRate(coveredS > 0 ? w.count / coveredS : null)}</td>
      <td class="num">${fmtRate(lastValue(s.per_second))}</td>
      <td class="num">${fmtMs(w.p50_ms)}</td>
      <td class="num">${fmtMs(w.p95_ms)}</td>
      <td class="num">${fmtMs(w.p99_ms)}</td>
      <td class="num ${w.errors > 0 ? 'bad' : ''}">${fmtCount(w.errors)}</td>
    </tr>`;
  }).join('');
  const th = (label, tip) => `<th class="num" title="${esc(tip)}">${label}</th>`;
  return `<div class="admin-card ophist-table-card">
    <div class="admin-card-title" title="Every operation that ran in the window, timed inside the database.">OPERATIONS IN THIS WINDOW</div>
    <table class="tbl ophist-table">
      <thead><tr><th>Operation</th>
        ${th('Count', 'How many ran in the window.')}
        ${th('Per second', 'Count divided by the time the window has samples for.')}
        ${th('Now', `Per second over the latest point (the last ${h.step_ms / 1000} s covered).`)}
        ${th('p50', 'Median latency over the whole window.')}
        ${th('p95', '95th-percentile latency over the whole window.')}
        ${th('p99', '99th-percentile latency over the whole window.')}
        ${th('Errors', 'How many failed in the window.')}</tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="text-muted ophist-note">Latency is read from histograms, so each figure is within about 25%. Click a row to chart its latency over time.</div>
  </div>`;
}

/** The charts to draw: each a title, a unit and up to three series of one unit. */
function historyCharts(h) {
  const ops = h.operations ?? {}, rates = h.rates ?? {}, gauges = h.gauges ?? {};
  const charts = [];
  const opSeries = (names) => names.filter(o => ops[o]).map(o => ({ name: OP_LABELS[o], values: ops[o].per_second }));
  const add = (c) => { if (c.series.length && c.series.some(s => s.values.some(v => v != null && v > 0))) charts.push(c); };
  const sum = (...lists) => {
    const present = lists.filter(Boolean);
    if (!present.length) return null;
    return h.at_ms.map((_, i) => present.reduce((s, l) => s + (l[i] ?? 0), 0));
  };

  add({ title: 'Reads and writes per second', fmt: fmtRate, series: opSeries(['get', 'put', 'delete']),
        tip: 'Documents or KV values read, written and deleted by key.' });
  add({ title: 'Scans and queries per second', fmt: fmtRate, series: opSeries(['scan', 'query']),
        tip: 'Scan pages and field-index queries.' });
  add({ title: 'Searches per second', fmt: fmtRate, series: opSeries(['search', 'filtered_search']),
        tip: 'Semantic searches, with and without a field filter.' });
  const op = opsHistory.op && ops[opsHistory.op];
  if (op) {
    add({ title: `Latency: ${OP_LABELS[opsHistory.op] ?? opsHistory.op}`, fmt: fmtMs, series: [
      { name: 'p50', values: op.p50_ms }, { name: 'p95', values: op.p95_ms }, { name: 'p99', values: op.p99_ms }],
      tip: `${OP_TIPS[opsHistory.op] ?? ''} Pick another operation in the table above.` });
  }
  if (gauges.vector_queue_depth) {
    add({ title: 'Embed queue', fmt: fmtCount, series: [{ name: 'Waiting', values: gauges.vector_queue_depth }],
          tip: 'Documents waiting for the vector worker, counted at each sample.' });
  }
  if (ops.embed) {
    add({ title: 'Embeds per second', fmt: fmtRate, series: [
      { name: 'Embedded', values: ops.embed.per_second }, { name: 'Failed', values: ops.embed.errors_per_second }],
      tip: 'Documents the vector worker embedded, and embeds that failed (each is retried). A queue drains at embeds/s minus the rate writes add to it.' });
  }
  const applied = sum(rates.index_changes_applied_by_worker, rates.index_changes_applied_by_writers, rates.index_changes_applied_by_barriers);
  if (rates.index_changes_queued || applied) {
    add({ title: 'Field-index changes per second', fmt: fmtRate, series: [
      rates.index_changes_queued && { name: 'Queued', values: rates.index_changes_queued },
      applied && { name: 'Applied', values: applied },
      rates.index_changes_applied_by_writers && { name: 'By writers', values: rates.index_changes_applied_by_writers },
    ].filter(Boolean), tip: 'Changes writes queued for the field indexes, and those applied. Applied by writers means the worker fell behind.' });
  }
  if (gauges.field_index_pending) {
    add({ title: 'Field-index changes waiting', fmt: fmtCount, series: [{ name: 'Waiting', values: gauges.field_index_pending }],
          tip: 'Changes queued and not yet applied: about how far field queries lag writes.' });
  }
  add({ title: 'WAL fsyncs per second', fmt: fmtRate, series: [
    rates.wal_commit_rounds && { name: 'Main WAL', values: rates.wal_commit_rounds },
    rates.vector_wal_fsyncs && { name: 'Vector index WAL', values: rates.vector_wal_fsyncs },
  ].filter(Boolean), tip: 'Fsyncs of each log: the durability cost of writes. Concurrent writes share one.' });
  add({ title: 'Bytes written per second', fmt: fmtBytesRate, series: [
    rates.wal_bytes_appended && { name: 'Main WAL', values: rates.wal_bytes_appended },
    rates.vector_wal_bytes_appended && { name: 'Vector index WAL', values: rates.vector_wal_bytes_appended },
    rates.compaction_bytes_merged && { name: 'Compaction', values: rates.compaction_bytes_merged },
  ].filter(Boolean), tip: 'Bytes appended to the logs, and bytes LSM compaction merged.' });
  add({ title: 'Value-log GC bytes per second', fmt: fmtBytesRate, series: [
    rates.vlog_gc_bytes_reclaimed && { name: 'Reclaimed', values: rates.vlog_gc_bytes_reclaimed },
    rates.vlog_gc_bytes_rewritten && { name: 'Rewritten', values: rates.vlog_gc_bytes_rewritten },
  ].filter(Boolean), tip: 'Space GC handed back, and survivors it rewrote to do so (its cost).' });
  return charts;
}

// A shared tooltip for every chart.
function historyTooltip() {
  let el = document.getElementById('ophist-tooltip');
  if (!el) {
    el = document.createElement('div');
    el.id = 'ophist-tooltip';
    el.className = 'ophist-tooltip';
    document.body.appendChild(el);
  }
  return el;
}

/**
 * One line chart: time on x (the window), the series' unit on y from 0. A line
 * breaks where a point does not start where the previous one ended (a restart
 * or a gap in the samples).
 */
function drawLineChart(el, h, chart) {
  if (!el) return;
  const width = Math.max(280, el.clientWidth || 420), height = 170;
  const m = { top: 8, right: 12, bottom: 22, left: 56 };
  const x = d3.scaleTime().domain([h.now_ms - h.window_ms, h.now_ms]).range([m.left, width - m.right]);
  const max = d3.max(chart.series, s => d3.max(s.values, v => v ?? 0)) || 1;
  const y = d3.scaleLinear().domain([0, max * 1.1]).nice(4).range([height - m.bottom, m.top]);

  // Points that start after the previous one ended do not connect to it.
  const joins = h.at_ms.map((t, i) => i > 0 && t - h.span_ms[i] <= h.at_ms[i - 1] + h.sample_interval_ms / 2);

  const legend = chart.series.length > 1
    ? `<div class="ophist-legend">${chart.series.map((s, i) =>
        `<span><i style="background:${SERIES_COLOURS[i]}"></i>${esc(s.name)}</span>`).join('')}</div>`
    : '';
  el.innerHTML = legend;
  const svg = d3.select(el).append('svg').attr('width', width).attr('height', height).attr('class', 'ophist-svg');

  // Grid and axes, recessive.
  svg.append('g').selectAll('line').data(y.ticks(4)).join('line')
    .attr('x1', m.left).attr('x2', width - m.right).attr('y1', d => y(d)).attr('y2', d => y(d)).attr('class', 'ophist-grid-line');
  svg.append('g').selectAll('text').data(y.ticks(4)).join('text')
    .attr('x', m.left - 6).attr('y', d => y(d) + 3).attr('text-anchor', 'end').attr('class', 'ophist-axis').text(d => chart.fmt(d));
  svg.append('g').selectAll('text').data(x.ticks(5)).join('text')
    .attr('x', d => x(d)).attr('y', height - 6).attr('text-anchor', 'middle').attr('class', 'ophist-axis')
    .text(d => d3.timeFormat('%H:%M')(d));

  // Restarts: a run that began inside the window.
  for (const r of (h.runs ?? []).slice(1)) {
    const rx = x(r.first_sample_ms);
    svg.append('line').attr('x1', rx).attr('x2', rx).attr('y1', m.top).attr('y2', height - m.bottom).attr('class', 'ophist-restart');
    svg.append('text').attr('x', rx + 3).attr('y', m.top + 9).attr('class', 'ophist-axis').text('restart');
  }

  chart.series.forEach((s, i) => {
    const pts = h.at_ms.map((t, j) => ({ t, v: s.values[j], join: joins[j] }));
    // A gap: an undefined point before every point that does not join.
    const withGaps = [];
    pts.forEach(p => { if (!p.join) withGaps.push({ t: p.t, v: null }); withGaps.push(p); });
    const line = d3.line().defined(d => d.v != null).x(d => x(d.t)).y(d => y(d.v));
    svg.append('path').attr('d', line(withGaps)).attr('fill', 'none').attr('stroke', SERIES_COLOURS[i])
      .attr('stroke-width', 2).attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round');
    // A lone point (no neighbour to draw a line to) still shows.
    withGaps.forEach((p, j) => {
      const prev = withGaps[j - 1], next = withGaps[j + 1];
      if (p.v != null && (prev?.v == null) && (next?.v == null)) {
        svg.append('circle').attr('cx', x(p.t)).attr('cy', y(p.v)).attr('r', 3).attr('fill', SERIES_COLOURS[i]);
      }
    });
  });

  // Hover: a crosshair at the nearest point and every series' value there.
  const cross = svg.append('line').attr('class', 'ophist-cross').attr('y1', m.top).attr('y2', height - m.bottom).style('display', 'none');
  const dots = chart.series.map((_, i) => svg.append('circle').attr('r', 4).attr('fill', SERIES_COLOURS[i])
    .attr('stroke', 'var(--bg-2)').attr('stroke-width', 2).style('display', 'none'));
  const tip = historyTooltip();
  svg.append('rect').attr('x', m.left).attr('y', m.top).attr('width', width - m.left - m.right).attr('height', height - m.top - m.bottom)
    .attr('fill', 'transparent')
    .on('mousemove', (ev) => {
      const [mx] = d3.pointer(ev);
      const t = x.invert(mx).getTime();
      const idx = d3.minIndex(h.at_ms, a => Math.abs(a - t));
      if (idx < 0) return;
      const px = x(h.at_ms[idx]);
      cross.attr('x1', px).attr('x2', px).style('display', null);
      chart.series.forEach((s, i) => {
        const v = s.values[idx];
        dots[i].style('display', v == null ? 'none' : null).attr('cx', px).attr('cy', v == null ? 0 : y(v));
      });
      const from = new Date(h.at_ms[idx] - h.span_ms[idx]).toLocaleTimeString();
      const to = new Date(h.at_ms[idx]).toLocaleTimeString();
      tip.innerHTML = `<div class="ophist-tooltip-time">${from} – ${to}</div>` + chart.series.map((s, i) =>
        `<div><i style="background:${SERIES_COLOURS[i]}"></i>${esc(s.name)} <b>${chart.fmt(s.values[idx])}</b></div>`).join('');
      tip.style.display = 'block';
      const pad = 14;
      const left = ev.clientX + pad + tip.offsetWidth > window.innerWidth ? ev.clientX - pad - tip.offsetWidth : ev.clientX + pad;
      tip.style.left = left + 'px';
      tip.style.top = (ev.clientY + pad) + 'px';
    })
    .on('mouseleave', () => {
      cross.style('display', 'none');
      dots.forEach(d => d.style('display', 'none'));
      tip.style.display = 'none';
    });
}
