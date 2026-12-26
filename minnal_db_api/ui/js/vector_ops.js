/**
 * vector_ops.js — Admin → Vector Indexes.
 *
 * With no semantic-search store selected in the sidebar, the tab shows every
 * vector store: queue totals, indexing progress, corruption and the
 * retried-entries browser. With one selected, it shows that
 * store in detail: its queue, actions and queue browser (Overview), its
 * partition (postings, sizes, maintenance), its centres, its code metrics (centre
 * drift and friends), the recall check that says whether a rebuild helps, the
 * rebuild itself, the recorded history of all three, and the store's
 * vector-index settings beside the server's defaults.
 *
 * Endpoints (minnal branch dynamic-rabitq-index):
 *   GET  /admin/indices/{ns}/vector/partition[?codes=true]
 *   GET  /admin/indices/{ns}/vector/postings
 *   GET  /admin/indices/{ns}/vector/centres
 *   GET  /admin/indices/{ns}/vector/recall-check
 *   POST /admin/indices/{ns}/vector/rebuild
 *   GET  /admin/indices/{ns}/vector/history
 *   GET  /admin/indices/{ns}/vector/corruption-metrics
 *   GET  /admin/indices/vector/settings
 *   GET  /admin/indices/progress, /admin/indices/vector/queue/summary,
 *        /admin/indices/vector/corruption-metrics (the all-stores view)
 */

const vops = {
  ns:          null,
  sub:         'overview',   // overview | decision | partition | codes | postings | centres | history | settings
  queue:       null,         // this store's embedding-queue counts ({ pending, exhausted, … })
  progress:    null,         // this store's indexing progress
  partition:   null,         // GET partition (memory only)
  corruption:  null,         // per-namespace corruption counters
  history:     [],           // every record, newest first
  historyTtl:  null,         // seconds
  server:      null,         // GET /admin/indices/vector/settings (server-wide)
  lastCheck:   null,         // the check run from this page, if any
  checking:    false,
  computingCodes: false,
  postings:    { sort: 'id', order: 'asc', state: 'active', codes: false, limit: 100, stack: [null], idx: 0, data: null, next: null },
  centres:     { sort: 'id', order: 'asc', state: '', codes: false, limit: 100, stack: [null], idx: 0, data: null, next: null },
  historyKind: 'all',
  rebuildPoll: null,
  loadError:   null,
};

// ── Explanations (tooltips and the help blocks) ──────────────────────────────
// Kept in one place: today's review found these terms easy to mix up, so every
// label in the tab says what it measures and what to do about it.
const VTIP = {
  // partition shape
  postings: 'Live postings (IVF clusters) a search can probe. Each holds the chunks nearest its centre. Each search reads its max_probes nearest postings (every posting when there are fewer).',
  retired: 'Postings emptied by a split, merge or rebuild. Kept only as small records (for the split/merge lineage); never searched, hold no keys.',
  centres: 'Centres stored, including those of retired postings. A chunk code keeps the centre it was encoded against until the document is re-embedded, so old centres stay.',
  entries: 'One per (document, posting) pair: a document whose chunks fall in 3 postings counts 3.',
  chunks: 'Sentence-window chunks indexed for Pass 1 (one code each, pass1_bits per dimension), across live postings.',
  sizes: 'Chunks per live posting: 10th, 50th and 90th percentile, and the largest. A posting splits above the split limit and merges at or below the merge limit.',
  target: 'target_posting_size: the posting size maintenance aims for, in chunks.',
  split_limit: 'A posting holding more chunks than this (2 × target) is split in two by the maintenance task.',
  merge_limit: 'A posting holding this many chunks or fewer (split limit × merge_ratio) is merged into a nearby posting.',
  splits_total: 'Postings created by a split, halved: the splits since the namespace began (from the stored lineage).',
  unfinished: 'Maintenance operations (split, reassign, merge, rebuild) a crash interrupted. They are finished at startup; should be 0 on a running server.',
  // maintenance since load
  m_splits: 'Postings split since the partition loaded (server start or first use).',
  m_merges: 'Small postings merged away since the partition loaded.',
  m_reassigns: 'Reassignment passes run after splits (LIRE: chunks in the split posting and its neighbours that may now be nearer another posting).',
  m_reassign_candidates: 'Chunks the reassignment passes found might be nearer another posting.',
  m_reassign_moves: 'Of those, chunks actually moved to another posting.',
  m_drain_moves: 'Chunks copied out of postings that a split or merge drained.',
  m_rebuilds: 'Rebuilds run since the partition loaded.',
  m_rebuild_moves: 'Chunks a rebuild moved into its fitted postings (every chunk, once per rebuild).',
  m_moves_total: 'All chunk moves by ongoing maintenance (reassign + drain), excluding rebuilds: the write cost of keeping the partition in shape.',
  // corruption
  c_sparse: 'Pass-1 (chunk code) entries search skipped because they did not decode, since server start. Should be 0; if not, run Reindex All on the store (Overview sub-tab) to re-embed its documents.',
  c_dense: 'Pass-2 (8-bit whole-document) entries search skipped because they did not decode, since server start. Should be 0.',
  c_total: 'Sum of the two. Any non-zero value means some documents are silently missing from search results.',
  // rebuild
  rb_state: 'running, done or failed: the last rebuild of this store since the server started.',
  rb_requested: 'Postings asked for. Empty: as many as were active, so searches probe about as many as before.',
  rb_before: 'Active postings before the rebuild.',
  rb_fitted: 'Postings k-means fitted (a centre no chunk was nearest is dropped).',
  rb_after: 'Active postings after the follow-up splits (k-means does not balance sizes, so a few oversized postings are split).',
  rb_chunks: 'Chunks the rebuild read and moved.',
  rb_iterations: 'k-means (Lloyd) iterations run.',
  rb_moved: 'Chunks moved into the fitted postings.',
  // codes
  foreign: 'Share of chunk codes encoded against a different centre from their current posting\'s. A split, merge or rebuild moves a chunk without re-encoding it. Search scores every code against its own centre, so a foreign code is still scored correctly, only a little less precisely.',
  zero_centre: 'Share of codes still encoded against the zero centre: written while the store was one root posting, before its first split. Scored correctly; re-embedding encodes them against a real centre.',
  drift_mean: 'Centre drift = ‖c − c′‖ / ‖r‖: how far the code\'s current posting centre c′ is from the centre c it was encoded against, relative to the code\'s residual length ‖r‖. 0 = the code sits in the posting it was encoded in. It measures CODE PRECISION, not partition quality. A rebuild RAISES it (moves every code, re-encodes none); only re-embedding (vector reindex-all) resets it.',
  drift_p90: '90th percentile of centre drift over the codes: the tail of the codes that have moved furthest.',
  error_band: 'Mean error_bound of the chunk (Pass-1) codes, in score units: the width of the estimator\'s confidence band, proportional to each code\'s residual length. Larger = less precise Pass-1 scores.',
  reencode: 'The (up to) 20 postings with the highest mean drift: where re-embedding would restore the most code precision. NOT a reason to rebuild.',
  // recall check
  verdict: 'read_in_full: every search already reads every posting, so no partition can change its results. ok: overlap@10 ≥ the threshold. below_target: searches miss part of what a full read finds. empty: nothing stored.',
  overlap: 'Overlap@k: of the top k documents a full read (every posting) returns, the share the normal search also returns from the postings it reads (max_probes). 1.0 = reading fewer postings loses nothing. Compare a check before and after a change (same seed), not against a fixed bar: the level differs by data.',
  overlap_p10: '10th percentile of overlap@10 over the sampled queries: how bad the worst tenth of queries are.',
  query_source: 'cached_queries: real recent queries from the query-embedding cache (the reliable signal). stored_chunks: fewer than 20 queries were cached, so stored chunks were used as queries; they can miss what a rebuild does for real queries.',
  seed: 'The sample\'s seed. Re-run with the same seed to search the same queries, e.g. before and after a rebuild.',
  sampled: 'Queries searched (each twice: normal search and full read).',
  max_probes_used: 'Postings (clusters) the normal search read at most (max_probes): the store\'s, or this check\'s override.',
  read_share: 'Mean share of the store\'s entries one normal search read. Near 1.0, a rebuild cannot change results.',
  probes_mean: 'Mean postings one normal search probed.',
  reference_full: 'Whether the reference search read every posting. Above 500,000 entries it reads the nearest postings up to that many instead (memory bound), so the reference is not a full read.',
  reference_share: 'Mean share of entries the reference search read.',
  search_ms: 'Mean time of a normal search during the check.',
  full_read_ms: 'Mean time of a full read during the check. The check costs about sample × (search + full read).',
  elapsed_ms: 'Wall time of the whole check.',
  min_overlap: 'Overlap@10 below which the verdict is below_target.',
  // settings
  embedding_model: 'Embedding model this store asks the service for. Fixed for the store\'s life.',
  embedding_dim: 'Embedding dimension. Fixed for the store\'s life.',
  window_size: 'Sentences per document chunk (sliding window). Fixed: changing it would leave old documents with old chunks.',
  sliding_size: 'Sentences the chunk window advances by. Fixed.',
  pass1_bits: 'Bits per dimension of chunk (Pass-1) codes: 1 (default), 2 or 4. Chosen when semantic search is enabled, then fixed. Wider codes rank Pass-1 candidates better and keep more chunks in their nearest posting, at the cost of Pass-1 storage (about 1.7× at 2 bits, 3× at 4) and, at 4 bits, slower searches.',
  pass2_bits: 'Bits per dimension of whole-document (Pass-2) codes. Read-only.',
  pass2_centre: 'Centre whole-document codes are encoded against ("zero": no partition centre, so they never drift).',
  rotation_seed: 'Seed of the random rotation codes and queries are computed in. Read-only.',
  min_probes: 'Floor on the postings (clusters) a search reads, for overrides that lower max_probes.',
  max_probes: 'Postings (clusters) a search reads first: its nearest this many, or every posting when the store has fewer. Under the adaptive probe strategy a search that finds too few candidates there reads on, up to probe_ceiling; under fixed it stops. Changeable; overridable per request. Raising it is the remedy when a rebuild does not raise overlap.',
  probe_strategy: 'adaptive (default): read the nearest max_probes postings, then keep reading the next-nearest in waves until Pass 1 has first_pass_top_k documents (matching ones, for a filtered search) or has read probe_ceiling postings; nothing extra when the first max_probes hold enough. fixed: read max_probes postings and stop, which bounds a search\'s cost. Overridable per request.',
  probe_ceiling: 'Most postings an adaptive search reads (at least max_probes, at most 4,096; default 4,096). Overridable per request.',
  filter_strategy: 'How a filtered search applies its predicate. auto (default): score every matching document directly when that is estimated cheaper than reading the index, switching to it mid-search if the index holds the matches more sparsely than estimated. exact: always score every match. inline: always read the index, checking the predicate on each candidate. A predicate matching at most first_pass_top_k documents always scores every match. Overridable per request.',
  chunk_weight: 'Share of a result\'s final score that comes from its best-matching chunk, 0 to 1; the rest is the whole document\'s score. 0 (default) ranks by the whole document alone. Around 0.5 can help when documents are long and one passage is what makes them relevant; it can also make ranking worse, so measure it on your own data. Above 0, a filtered search that scores every match directly takes longer. Overridable per request.',
  first_pass_top_k: 'Candidates Pass 1 hands to Pass 2 for re-ranking.',
  top_k: 'Results returned by default.',
  target_posting_size: 'Target posting size in chunks; split above 2 × target.',
  reassign_range: 'Nearest postings re-checked after a split (LIRE reassignment).',
  merge_ratio: 'Merge limit as a share of the split limit.',
  skip_uncertain_moves: 'Skip reassignment moves whose gain is within the code\'s error bound.',
  split_samples: 'Balanced 2-means: members sampled per iteration.',
  split_init_trials: 'Balanced 2-means: random starting pairs tried.',
  split_max_iters: 'Balanced 2-means: iteration cap.',
  split_lambda_factor: 'Balanced 2-means: balance factor (how strongly it keeps the halves equal).',
  // server
  embedding_service_url: 'Where the server sends embedding requests. Server-wide.',
  supported_models: 'Models stores may use (name → dimension). Empty: any model the embedding service serves.',
  embedding_request_timeout_secs: 'Overall timeout of one embedding request.',
  embedding_connect_timeout_secs: 'Connect timeout of one embedding request.',
  query_embedding_cache_ttl_secs: 'How long a query\'s embedding is cached. The recall check samples these cached queries.',
  partition_history_ttl_secs: 'How long recall checks, code-health reads and rebuilds are kept in the history (partition_history_ttl_secs).',
  maintenance_threads: 'Namespaces the partition maintenance task maintains at once.',
  rebuild_threads: 'Threads a rebuild\'s k-means uses (on its own pool, never the search pool).',
  max_rebuild_threads: 'Hard cap on rebuild threads.',
  max_sample: 'Most queries one recall check may sample.',
  min_cached_queries: 'Fewer cached queries than this and the check uses stored chunks instead.',
  max_reference_entries: 'Most entries the check\'s reference search reads (its memory bound).',
  default_min_overlap: 'Default overlap@10 threshold of the recall check.',
  first_wave_postings: 'Postings a search on this store reads first: its nearest max_probes, or every live posting when there are fewer. Under the adaptive probe strategy a search reads more only when these hold too few candidates, up to probe_ceiling.',
};

const vt = (k) => VTIP[k] ?? '';
const vrow = (k, v, cls, tip) =>
  `<div class="stat-row"><span class="stat-key"${tip ? ` title="${esc(tip)}"` : ''}>${k}</span>
   <span class="stat-val ${cls ?? ''}">${v}</span></div>`;
const pct = (x, d = 1) => (x == null ? '—' : `${(x * 100).toFixed(d)}%`);
const num3 = (x) => (x == null ? '—' : Number(x).toFixed(3));
const when = (ms) => (ms ? new Date(ms).toLocaleString() : '—');
const ago = (ms) => {
  if (!ms) return '';
  const s = Math.max(0, (Date.now() - ms) / 1000);
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
};
const durMs = (ms) => (ms == null ? '—' : ms < 1000 ? `${ms.toFixed(1)} ms` : `${(ms / 1000).toFixed(2)} s`);

function semanticStores() {
  return [...state.stores, ...state.kvStores]
    .filter(s => s.semantic_search_enabled)
    .sort((a, b) => a.namespace.localeCompare(b.namespace));
}
function vopsStore() { return semanticStores().find(s => s.namespace === vops.ns) ?? null; }
function vopsSettings() { return vopsStore()?.vector_index ?? null; }

/** Postings a search reads first on this store now: max_probes, or all of them when fewer. */
function effectiveProbes(settings, postings) {
  const s = settings?.search;
  if (!s) return null;
  return Math.min(Math.max(s.max_probes, s.min_probes ?? 1), postings);
}

// ── Tab entry ────────────────────────────────────────────────────────────────
/** The sidebar's store when it has a vector index, else null. */
function vectorDetailStore() {
  const sel = state.selectedStore;
  return sel?.semantic_search_enabled && state.selectedStoreType !== 'system' ? sel : null;
}

function renderVectorIndexesTab() {
  const el = document.getElementById('admin-vector-panel');
  if (!el) return;
  if (!semanticStores().length) {
    el.innerHTML = `<div class="welcome"><p class="welcome-icon">🧭</p>
      <p>No store has semantic search enabled. Enable it on a store (Schema tab) to see its vector index here.</p></div>`;
    return;
  }
  // The store comes from the sidebar; this tab has no picker of its own.
  const empty = indexTabEmptyHtml('vector index', s => !!s.semantic_search_enabled);
  if (empty) { el.innerHTML = empty; return; }
  const sel = vectorDetailStore();
  if (!sel) { renderVectorLanding(el); return; }
  if (sel.namespace !== vops.ns) resetVopsStore(sel.namespace);

  const tabs = [
    ['overview', 'Overview'],
    ['decision', 'Rebuild'],
    ['partition', 'Partition'],
    ['codes', 'Code metrics'],
    ['postings', 'Postings'],
    ['centres', 'Centres'],
    ['trace', 'Probe trace'],
    ['history', 'History'],
    ['settings', 'Settings'],
  ];
  el.innerHTML = `
    <div class="section vops-head">
      <div class="section-header">
        <span class="vops-crumbs">
          <a class="vops-crumb" onclick="clearStoreSelection()" title="Clear the sidebar selection and show every vector store">All vector stores</a>
          <span class="text-muted">/</span>
          <span class="vops-ns-name" title="The store selected in the sidebar">${esc(vops.ns)}</span>
        </span>
        <button class="btn btn-secondary btn-sm" onclick="loadVectorOps()">↻ Refresh</button>
      </div>
      <div class="sub-tab-nav">
        ${tabs.map(([id, label]) => `<button class="sub-tab-btn ${vops.sub === id ? 'active' : ''}" data-vops-tab="${id}" onclick="switchVopsTab('${id}')">${label}</button>`).join('')}
      </div>
    </div>
    <div id="vops-body"><div class="spinner"></div></div>`;
  loadVectorOps();
}

/** Refresh whichever view of the tab is showing. */
function refreshVectorIndexes() {
  return vectorDetailStore() ? loadVectorOps() : loadVectorLanding();
}

/** Forget everything loaded for the previous store. */
function resetVopsStore(ns) {
  vops.ns = ns;
  resetProbeTrace(ns);
  if (vops.rebuildPoll) { clearInterval(vops.rebuildPoll); vops.rebuildPoll = null; }
  vops.partition = null;
  vops.history = [];
  vops.corruption = null;
  vops.queue = null;
  vops.progress = null;
  vops.lastCheck = null;
  vops.postings = { ...vops.postings, stack: [null], idx: 0, data: null, next: null };
  vops.centres = { ...vops.centres, stack: [null], idx: 0, data: null, next: null };
}

// ── All vector stores ────────────────────────────────────────────────────────
function renderVectorLanding(el) {
  el.innerHTML = `
    ${guideVectorLanding()}
    <div class="admin-actions">
      <button class="btn btn-secondary" onclick="loadVectorLanding()">↻ Refresh</button>
    </div>
    <div id="vidx-landing"><div class="spinner"></div></div>
    ${renderVqBrowserHtml(null)}`;
  loadVectorLanding();
}

async function loadVectorLanding() {
  const area = document.getElementById('vidx-landing');
  if (!area) return;
  const [progress, summary, corruption] = await Promise.all([
    Api.indicesProgress().catch(() => null),
    Api.vectorQueueSummary().catch(() => null),
    Api.vectorCorruptionMetrics().catch(() => null),
  ]);
  if (!document.getElementById('vidx-landing')) return;
  vqState.maxRetries = summary?.max_retries_configured ?? 0;
  area.innerHTML = `
    ${renderVectorStoresTable(progress?.vector_progress ?? [], summary?.by_namespace ?? [], corruption ?? {})}
    ${renderVectorQueueSummarySection(summary)}`;
  loadLandingRebuildAdvice();
}

/** Fill each row's Rebuild cell: the store's partition and history, then the decision. */
function loadLandingRebuildAdvice() {
  for (const s of semanticStores()) {
    Promise.all([Api.vectorPartition(s.namespace, false), Api.vectorHistory(s.namespace, null, 1000)])
      .then(([p, h]) => decideRebuild(p, h.records ?? [], s.vector_index))
      .then(d => setRebuildCell(s.namespace, `
          <span class="stat-val ${{ good: 'good', warn: 'warn', info: 'info', unknown: 'muted' }[d.level]}"
                title="${esc(`${d.title}. ${d.text}`)}">${esc(d.short)}</span>`),
            e => setRebuildCell(s.namespace, `<span class="text-muted" title="${esc(e.message)}">—</span>`));
  }
}
function setRebuildCell(ns, html) {
  const cell = document.querySelector(`#vidx-landing td[data-rebuild-ns="${CSS.escape(ns)}"]`);
  if (cell) cell.innerHTML = html;
}

function renderVectorStoresTable(progress, byNs, corruption) {
  const prog  = Object.fromEntries(progress.map(p => [p.namespace, p]));
  const queue = Object.fromEntries(byNs.map(q => [q.namespace, q]));
  const corruptTotal = Object.values(corruption).reduce((n, m) => n + (m?.total ?? 0), 0);
  const rows = semanticStores().map(s => {
    const ns = s.namespace;
    const type = s.store_type === 'kv' ? 'kv' : 'doc';
    const p = prog[ns];
    const pct = Math.min(p?.progress_pct ?? 0, 100);
    const color = pct >= 90 ? 'var(--success)' : pct >= 50 ? 'var(--warning)' : 'var(--error)';
    const pending = queue[ns]?.pending ?? 0;
    const exhausted = queue[ns]?.exhausted ?? 0;
    const skipped = corruption[ns]?.total ?? 0;
    const queueHtml = pending === 0 && exhausted === 0
      ? '<span class="text-muted">idle</span>'
      : [
          pending   > 0 ? `<span class="stat-val warn">${fmt(pending)} pending</span>` : '',
          exhausted > 0 ? `<span class="stat-val bad">${fmt(exhausted)} exhausted</span>` : '',
        ].filter(Boolean).join(' ');
    return `
      <tr>
        ${nsCell(ns, type)}
        <td>${p ? `
          <div class="vidx-progress">
            <div class="progress-wrap"><div class="progress-bar" style="width:${pct}%;background:${color}"></div></div>
            <span>${pct.toFixed(1)}% · ${fmt(p.indexed_approx)}</span>
          </div>` : '<span class="text-muted">—</span>'}</td>
        <td>${queueHtml}</td>
        <td><span class="stat-val ${skipped > 0 ? 'bad' : 'good'}">${fmt(skipped)}</span></td>
        <td data-rebuild-ns="${esc(ns)}"><span class="text-muted">…</span></td>
        <td style="text-align:right">
          <button class="btn btn-xs btn-accent" onclick="selectStore('${esc(ns)}', '${type}')"
                  title="Select ${esc(ns)} in the sidebar and open its vector index">Open →</button>
        </td>
      </tr>`;
  }).join('');
  return `
    <div class="section">
      <div class="section-header"><span class="section-title">VECTOR STORES (${semanticStores().length})</span></div>
      ${corruptTotal > 0 ? `<div class="alert alert-error">${fmt(corruptTotal)} corrupt vector entries were skipped on read since server start: searches on those stores are degraded. Run Reindex All on the affected store to re-embed its documents.</div>` : ''}
      <div class="tbl-wrap"><table class="tbl">
        <thead><tr>
          <th>Store</th>
          <th title="Documents embedded so far, as a share of the store (approximate).">Indexed</th>
          <th title="Embedding queue backlog: pending (awaiting embedding) and exhausted (gave up after max retries). 'idle' means the queue is empty.">Queue</th>
          <th title="Sparse (Pass-1) plus dense (Pass-2) entries skipped on read because their stored bytes did not decode, since server start. Should be 0.">Corrupt skipped</th>
          <th title="Would rebuilding the store's partition help? From its last recall check at its own max_probes and its last rebuild; hover a value for the reason, open the store for the steps.">Rebuild</th>
          <th></th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </div>`;
}

// ── Overview sub-tab (one store) ─────────────────────────────────────────────
function renderVopsOverview() {
  const ns = vops.ns;
  const q = vops.queue ?? {};
  const pending = q.pending ?? 0;
  const exhausted = q.exhausted ?? 0;
  const pr = vops.progress;
  const c = vops.corruption ?? {};
  const d = vops.partition ? vopsDecide() : null;
  return `
    ${d ? `
      <div class="vops-decision vops-${d.level} vops-decision-compact">
        <div>
          <div class="vops-decision-title">${esc(d.title)}</div>
          <div class="vops-decision-text">${esc(d.text)}</div>
        </div>
        <button class="btn btn-secondary btn-sm" onclick="switchVopsTab('decision')">Rebuild →</button>
      </div>` : ''}
    <div class="admin-grid">
      <div class="admin-card">
        <div class="admin-card-title" title="Documents waiting for the embedding worker. In-memory view of the queue namespace.">EMBEDDING QUEUE</div>
        ${vrow('Pending', fmt(pending), pending > 0 ? 'warn' : 'good', 'Documents enqueued and awaiting embedding (actionable + retrying + exhausted).')}
        ${vrow('Exhausted', fmt(exhausted), exhausted > 0 ? 'bad' : 'good', 'Entries that spent their retry budget: stuck until Retry Failed resets them, or they are removed.')}
        ${vrow('Max retries', fmt(vqState.maxRetries), '', 'Embedding attempts per entry before it becomes exhausted (server-wide).')}
      </div>
      <div class="admin-card">
        <div class="admin-card-title" title="Approximate: from the store's document count and its queue.">INDEXING</div>
        ${vrow('Indexed (approx.)', fmt(pr?.indexed_approx), '', 'Documents with a vector entry, approximately.')}
        ${vrow('Progress', pr ? `${Math.min(pr.progress_pct ?? 0, 100).toFixed(1)}%` : '—', (pr?.progress_pct ?? 100) >= 100 ? 'good' : 'warn', 'Indexed documents as a share of the store.')}
      </div>
      <div class="admin-card">
        <div class="admin-card-title" title="Entries skipped on read because their stored bytes did not decode, since server start.">CORRUPTION</div>
        ${vrow('Pass-1 skipped', fmt(c.sparse_corrupt_skipped), (c.sparse_corrupt_skipped ?? 0) > 0 ? 'bad' : 'good', vt('c_sparse'))}
        ${vrow('Pass-2 skipped', fmt(c.dense_corrupt_skipped), (c.dense_corrupt_skipped ?? 0) > 0 ? 'bad' : 'good', 'Dense (Pass-2) entries skipped because they did not decode, since server start. Should be 0.')}
      </div>
    </div>
    <div class="section">
      <div class="section-header"><span class="section-title">ACTIONS</span></div>
      <div class="admin-actions">
        <button class="btn btn-ghost" onclick="showReindexDocVectorModal('${esc(ns)}')"
                title="Re-enqueue a single document for embedding">Reindex Doc…</button>
        <button class="btn btn-ghost" onclick="adminVectorReindexAll('${esc(ns)}',this)"
                title="Re-enqueue every document of the store for embedding (runs in the background)">Reindex All</button>
        ${exhausted > 0 ? `
          <button class="btn btn-accent" onclick="adminVectorReindexFailed('${esc(ns)}',this)"
                  title="Reset exhausted entries so they are retried">Retry Failed (${fmt(exhausted)})</button>` : ''}
        <button class="btn btn-danger" onclick="adminVectorDropAll('${esc(ns)}',this)"
                title="Disable semantic search on the store and clear all its vector data">Drop Vector Index</button>
      </div>
    </div>
    ${renderVqBrowserHtml(ns)}`;
}

function switchVopsTab(id) {
  vops.sub = id;
  document.querySelectorAll('[data-vops-tab]').forEach(b => b.classList.toggle('active', b.dataset.vopsTab === id));
  renderVopsBody();
  if (id === 'postings' && !vops.postings.data) loadVopsPostings();
  if (id === 'centres' && !vops.centres.data) loadVopsCentres();
}

async function loadVectorOps() {
  const ns = vops.ns;
  vops.loadError = null;
  const body = document.getElementById('vops-body');
  if (body && !vops.partition) body.innerHTML = '<div class="spinner"></div>';
  const [p, h, c, srv, q, pr] = await Promise.allSettled([
    Api.vectorPartition(ns, false),
    Api.vectorHistory(ns, null, 1000),
    Api.vectorCorruptionMetricsNs(ns),
    vops.server ? Promise.resolve(vops.server) : Api.vectorServerSettings(),
    Api.vectorQueueSummary(),
    Api.indicesProgress(),
  ]);
  if (ns !== vops.ns) return; // switched meanwhile
  vops.partition = p.status === 'fulfilled' ? p.value : null;
  if (p.status === 'rejected') vops.loadError = p.reason.message;
  vops.history = h.status === 'fulfilled' ? h.value.records ?? [] : [];
  vops.historyTtl = h.status === 'fulfilled' ? h.value.ttl_secs : null;
  vops.corruption = c.status === 'fulfilled' ? c.value : null;
  if (srv.status === 'fulfilled') vops.server = srv.value;
  if (q.status === 'fulfilled') {
    vqState.maxRetries = q.value?.max_retries_configured ?? 0;
    vops.queue = q.value?.by_namespace?.find(x => x.namespace === ns) ?? { pending: 0, exhausted: 0 };
  }
  if (pr.status === 'fulfilled') vops.progress = pr.value?.vector_progress?.find(x => x.namespace === ns) ?? null;
  renderVopsBody();
  if (vops.sub === 'postings') loadVopsPostings();
  if (vops.sub === 'centres') loadVopsCentres();
  if (vops.partition?.rebuild?.state === 'running') startRebuildPoll();
}

function renderVopsBody() {
  const body = document.getElementById('vops-body');
  if (!body) return;
  if (vops.loadError && !vops.partition && vops.sub !== 'overview') {
    body.innerHTML = `<div class="alert alert-error">Could not load the partition of ${esc(vops.ns)}: ${esc(vops.loadError)}.
      This panel needs a minnal server from the dynamic-rabitq-index branch.</div>`;
    return;
  }
  const r = {
    overview: renderVopsOverview,
    decision: renderVopsDecision,
    partition: renderVopsPartition,
    codes: renderVopsCodes,
    postings: renderVopsPostings,
    centres: renderVopsCentres,
    history: renderVopsHistory,
    settings: renderVopsSettings,
    trace: renderVopsTrace,
  }[vops.sub];
  if (vops.sub !== 'trace') stopProbeTracePlay();
  body.innerHTML = (VOPS_GUIDES[vops.sub]?.() ?? '') + r();
  if (vops.sub === 'trace') drawProbeTrace();
}

// ── History helpers ──────────────────────────────────────────────────────────
const checks = () => vops.history.filter(r => r.kind === 'recall_check');
const rebuildsDone = () => vops.history.filter(r => r.kind === 'rebuild' && r.data?.state === 'done');
const codeRecords = () => vops.history.filter(r => r.kind === 'codes');
const ov10 = (d) => d?.overlap?.find(o => o.k === 10)?.mean;

/** Two checks comparable across a rebuild: same seed, query source and max_probes. */
function sameCheck(a, b) {
  return a && b && a.max_probes != null && a.seed === b.seed && a.query_source === b.query_source && a.max_probes === b.max_probes;
}

/** The decision for the store open in the detail view. */
function vopsDecide() {
  return decideRebuild(vops.partition, vops.history, vopsSettings());
}

/**
 * The decision for one store, from its partition, its history (newest first)
 * and its vector-index settings: the latest recall check, the last rebuild and
 * the postings a search reads. Returns { level: good|warn|info|unknown, short, title, text, steps[] }.
 */
function decideRebuild(partition, history, settings) {
  const p = partition ?? {};
  const allChecks = history.filter(r => r.kind === 'recall_check');
  const maxProbes = settings?.search?.max_probes;
  const probes = effectiveProbes(settings, p.postings ?? 0);
  // Only checks run at the store's own max_probes say what its searches lose;
  // a check with an override is a what-if and is shown apart.
  const cs = allChecks.filter(c => c.data.max_probes != null && c.data.max_probes === maxProbes);
  const latest = cs[0];
  const rb = history.find(r => r.kind === 'rebuild' && r.data?.state === 'done');
  if (p.rebuild?.state === 'running') {
    return { level: 'info', short: 'Rebuilding', title: 'A rebuild is running',
      text: 'Wait for it to finish (this page refreshes itself), then run a recall check with the same seed as your last one to see what it gained.', steps: [] };
  }
  if (maxProbes != null && maxProbes >= (p.postings ?? 0) && (p.postings ?? 0) > 0) {
    return { level: 'good', short: 'Not needed', title: 'No rebuild needed',
      text: `Every search reads the whole store: max_probes (${fmt(maxProbes)}) is at least the store's ${fmt(p.postings)} postings. No partition can change what a search finds.`,
      steps: ['This changes once the store has more postings than max_probes; check again then.'] };
  }
  if (!latest) {
    return { level: 'unknown', short: 'Not measured', title: 'Not measured yet',
      text: `Searches read ${probes && p.postings ? `the nearest ${fmt(probes)} of this store's ${fmt(p.postings)} postings` : 'part of this store'}${settings?.search?.probe_strategy === 'adaptive' ? ', and more only when those hold too few candidates' : ''}. Run a recall check (without a max_probes override) to see whether they miss results a full read would find.${allChecks.length ? ' Checks recorded so far used another max_probes, so they describe a different setting.' : ''}`,
      steps: ['Run a recall check (below).', 'If its verdict is below_target, rebuild, then run the check again with the same seed.'] };
  }
  const d = latest.data;
  const o = ov10(d);
  if (rb && rb.recorded_at_ms > latest.recorded_at_ms) {
    return { level: 'info', short: 'Re-check', title: 'Rebuild finished: measure what it gained',
      text: `The last check (overlap@10 ${pct(o)}) ran before the rebuild ${ago(rb.recorded_at_ms)}. Run the same check again to compare.`,
      steps: [`Run the recall check with seed ${d.seed ?? '(same)'}, no max_probes override (max_probes ${fmt(d.max_probes)}).`,
        'Keep the rebuild if overlap rose; if it did not, raise max_probes instead.'] };
  }
  if (d.verdict === 'read_in_full') {
    return { level: 'good', short: 'Not needed', title: 'No rebuild needed',
      text: 'Every sampled search already read every posting, so no partition can change its results.', steps: [] };
  }
  if (d.verdict === 'empty') {
    return { level: 'unknown', short: 'Empty', title: 'Nothing stored yet', text: 'The store has no vectors to check.', steps: [] };
  }
  if (d.verdict === 'ok') {
    return { level: 'good', short: 'Not needed', title: 'No rebuild needed',
      text: `Searches find ${pct(o)} of a full read's top 10 (threshold ${pct(d.min_overlap, 0)}), reading ${pct(d.read_share)} of the store.`, steps: [] };
  }
  // below_target
  if (rb && latest.recorded_at_ms > rb.recorded_at_ms) {
    const before = cs.find(c => c.recorded_at_ms < rb.recorded_at_ms && sameCheck(c.data, d));
    if (before) {
      const delta = (o - ov10(before.data)) * 100;
      if (delta >= 1) {
        return { level: 'warn', short: 'Raise max_probes', title: `The last rebuild helped (+${delta.toFixed(1)} points); keep it`,
          text: `Overlap@10 rose from ${pct(ov10(before.data))} to ${pct(o)}, still below ${pct(d.min_overlap, 0)}. The rest of the gap is how few postings a search reads, which no partition fixes.`,
          steps: [`Raise max_probes (now ${fmt(d.max_probes)}) if you need more recall, and check again with a max_probes override first.`] };
      }
      return { level: 'warn', short: 'Raise max_probes', title: 'A rebuild did not help: raise max_probes instead',
        text: `Overlap@10 moved ${delta >= 0 ? '+' : ''}${delta.toFixed(1)} points across the last rebuild (${pct(ov10(before.data))} → ${pct(o)}). The partition is not what loses results; reading too few postings is.`,
        steps: [`Try the check with a larger max_probes override (now ${fmt(d.max_probes)}); if it reaches the target, raise the store's max_probes.`] };
    }
    return { level: 'warn', short: 'Below target', title: 'Below target; cannot compare across the last rebuild',
      text: `Overlap@10 is ${pct(o)}. No check from before the last rebuild used the same seed, query source and max_probes, so its effect is unknown.`,
      steps: ['Run a check now (seed below), rebuild, and run the same check again.'] };
  }
  return { level: 'warn', short: 'Try a rebuild', title: 'Maybe: try a rebuild',
    text: `Searches find ${pct(o)} of a full read's top 10 (below ${pct(d.min_overlap, 0)}), reading ${pct(d.read_share)} of the store. A better-fitted partition may recover some of it; a too-small max_probes looks the same, so measure.`,
    steps: [`Rebuild (below).`, `When it is done, run the recall check again with seed ${d.seed ?? '(same)'} and the same max_probes.`,
      'Keep the rebuild if overlap rose; if it did not, raise max_probes instead.'] };
}

// ── Explanations shared by the Rebuild and Code metrics sub-tabs ─────────────
// One wording for both tabs, so the two never disagree.

function vopsTabLink(id, label) {
  return `<a class="vops-crumb" onclick="switchVopsTab('${id}')">${esc(label)}</a>`;
}

function explainDrift() {
  return `
      <p><b>What centre drift measures.</b> Chunks are grouped into <b>postings</b>. Each posting has a <b>centre</b>, which is a
        point in the middle of its chunks. A search reads only the postings whose centres are closest to the query. Each chunk is
        stored as a short <b>code</b> (1, 2 or 4 bits per dimension). The code describes the chunk's position relative to one
        centre: the centre of the posting where the chunk was first stored.</p>
      <p>When maintenance (a split, a merge or a rebuild) moves a chunk to another posting, its code is not rewritten. It still
        refers to its original centre. Search scores the code against that original centre, so the result is still correct.
        Centre drift measures how far the chunk's current centre is from its original one. A drift of 0 means the chunk has not
        moved. A higher drift means the chunk has moved further from where its code was written. A code does not become less
        precise when its chunk moves. A code rewritten against the current centre would probably be more precise, but drift does
        not measure by how much. Only re-embedding (vector reindex-all) rewrites the codes and resets drift to 0.</p>`;
}

function explainRebuild() {
  return `
      <p><b>What a rebuild does.</b> A rebuild reorganises all the postings. It calculates a new set of centres from the chunks
        in the store. It works from the chunks' codes, because their original embeddings are not stored. It then moves each
        chunk into the posting with the closest new centre. It does not call the embedding
        service, and it does not rewrite any codes. Each code still refers to the centre it was written against, and that
        original centre is kept exactly as it was: it is not recalculated. Only the location of each chunk changes.</p>
      <p>Why this helps: postings that grew one split at a time are not perfectly arranged. Some good matches end up in postings
        that a search does not read. After a rebuild, more of them are in the postings that searches do read. You see the
        difference most when searches read only a small share of the postings. To measure it, run a recall check before and after
        the rebuild.</p>`;
}

function explainCompare() {
  return `
      <p><b>How drift and a rebuild compare.</b> Drift shows <i>how far</i> chunks have moved since their codes were written. A
        rebuild changes <i>where</i> chunks are stored, so that searches find the right ones. Because a rebuild moves every chunk
        without rewriting its code, drift always goes up after a rebuild. This is expected and is not a problem. Do not rebuild
        because drift is high.</p>
      <p><b>Example.</b> Before a rebuild, a store might have a mean drift of 0.30 and a foreign share of 75% (the share of
        chunks whose code was written against a different centre from the one of the posting they are in now). After the
        rebuild, it might show a drift of about 0.48 and a foreign share of 100%, because every chunk has moved. Its recall check stays the same or improves.</p>`;
}

// ── Decision sub-tab ─────────────────────────────────────────────────────────
function renderVopsDecision() {
  const p = vops.partition ?? {};
  const dec = vopsDecide();
  const levelCls = { good: 'vops-good', warn: 'vops-warn', info: 'vops-info', unknown: 'vops-unknown' }[dec.level];
  const settings = vopsSettings();
  const maxProbes = settings?.search?.max_probes;
  const probes = effectiveProbes(settings, p.postings ?? 0);
  const latest = checks()[0];
  const atSetting = checks().find(c => c.data.max_probes != null && c.data.max_probes === maxProbes);
  const whatIf = latest && latest !== atSetting ? latest : null;
  const shown = vops.lastCheck ?? latest?.data;
  const rb = p.rebuild;
  const seed = latest?.data?.seed ?? 24301; // the server's default seed (0x5eed)
  return `
    <div class="admin-card vops-wide vops-explain">
      <div class="admin-card-title">WHAT A REBUILD DOES, AND HOW TO DECIDE</div>
      ${explainRebuild()}
      <p><b>When to run a rebuild.</b> Nothing starts a rebuild automatically: you decide when to run one. A rebuild is worth
        trying when all three of these are true:</p>
      <ul>
        <li>Searches read only part of the store. Each search first reads its nearest max_probes postings, and under the
          adaptive probe strategy reads on only when those hold too few candidates, so this is the case when the store has
          more postings than max_probes. Right now, each search first reads ${fmt(probes)} of this store's
          ${fmt(p.postings)} postings; the recall check reports how many it reads on average.</li>
        <li>A recall check at the store's own settings is below its threshold.</li>
        <li>The store's documents are indexed: its embedding queue (on the Overview tab) is empty or nearly empty, for example
          once a bulk load has finished. A rebuild fits its centres to the chunks stored at that moment.</li>
      </ul>
      <p>You cannot tell in advance from how the data arrived whether a rebuild will help, so measure it with the recall check
        (below). In tests, a rebuild gained up to a few points of overlap when searches read 1–5% of the postings, and made no
        difference to ranking at the default settings.</p>
      <p>A rebuild is not needed:</p>
      <ul>
        <li>when every search already reads the whole store;</li>
        <li>when the recall check is already at or above its threshold;</li>
        <li>because centre drift is high (see the ${vopsTabLink('codes', 'Code metrics')} tab);</li>
        <li>usually, just because many documents were deleted: merges keep the postings in shape as documents go.</li>
      </ul>
      <p>On a large store, prefer a quiet time. A rebuild's k-means step uses up to two CPU cores, and the rebuild then moves
        every chunk once. It takes seconds for tens of thousands of chunks and a few minutes for hundreds of thousands. It
        cannot start while another vector job of the store is running, such as a vector reindex.</p>
      ${explainCompare()}
      <p><b>Measuring a rebuild with the recall check.</b> The recall check is how you see what a rebuild changed. Run it once
        before the rebuild and once after, and keep everything else the same, so that the rebuild is the only difference
        between the two results.</p>
      <ol>
        <li><b>Before the rebuild.</b> Run a recall check. Leave Min probes and Max probes empty, so that the check uses the
          store's own settings. Note the seed and the overlap@10.</li>
        <li><b>Rebuild.</b> Start the rebuild, and wait until its state shows <code>done</code>.</li>
        <li><b>After the rebuild.</b> Run the check again with the same seed and the same number of queries, and again leave
          Min probes and Max probes empty. The Seed field already holds the seed of the last check.</li>
        <li><b>Compare.</b> The box at the top of this tab compares the two checks for you and shows how many points
          overlap@10 moved. A rise of 1 point or more means the rebuild helped. A smaller change means the postings were not
          what was losing results: searches read too few of them. Run the check with a larger Max probes, and if that reaches
          the threshold, raise the store's max_probes.</li>
      </ol>
      <p>Two checks can only be compared if they used the same seed, the same query source and the same max_probes. The box
        ignores checks that differ. The check prefers real queries, taken from the query cache. Searches made between the two
        checks can change that sample slightly. With fewer than ${vops.server?.recall_check?.min_cached_queries ?? 20} cached
        queries, the check uses stored chunks as queries instead. These are a weaker signal. They are also picked from the
        postings, which a rebuild replaces, so the checks before and after it will not use exactly the same chunks.</p>
      <p><b>Notes: why recall is measured, and what to do about it.</b></p>
      <ul>
        <li><b>What the recall check does.</b> It runs the same sample of queries twice. The first run is a normal search. The
          second run reads every posting, which shows the results a search would give if it read everything. Overlap@10 is the
          share of those top 10 results that the normal search also found. A rebuild can raise this number. The check does not
          call the embedding service.</li>
        <li><b>When a rebuild can help.</b> Only when a search reads fewer postings than the store has. If max_probes is equal to
          or larger than the number of postings, every search already reads the whole store. A rebuild cannot change its results
          then.</li>
        <li><b>While a rebuild runs.</b> It runs in the background, and searches and writes carry on as normal. You can cancel it
          in Admin → Lifecycle until its k-means step has finished. When it ends, normal maintenance splits any posting that is
          too large and merges any that is too small.</li>
        <li><b>Drift.</b> A rebuild always raises centre drift. This is expected, and drift is not a reason to rebuild. To lower
          drift, re-embed the store (vector reindex-all). The ${vopsTabLink('codes', 'Code metrics')} tab explains what drift
          measures and why it is tracked.</li>
      </ul>
    </div>

    <div class="vops-decision ${levelCls}">
      <div class="vops-decision-title">${esc(dec.title)}</div>
      <div class="vops-decision-text">${esc(dec.text)}</div>
      ${dec.steps.length ? `<ol class="vops-steps">${dec.steps.map(s => `<li>${esc(s)}</li>`).join('')}</ol>` : ''}
      <div class="vops-evidence">
        <span title="${esc(vt('first_wave_postings'))}">Reads ${fmt(probes)} of ${fmt(p.postings)} postings first
          (max_probes ${fmt(maxProbes)}, ${esc(settings?.search?.probe_strategy ?? 'adaptive')})</span>
        <span title="${esc(vt('overlap'))} Only checks at the store's own max_probes count here.">Last check at this setting: ${atSetting ? `${esc(atSetting.data.verdict)}, overlap@10 ${pct(ov10(atSetting.data))}, ${ago(atSetting.recorded_at_ms)}` : 'none'}</span>
        ${whatIf ? `<span title="A check run with another max_probes: what searches would lose reading that many postings. It does not describe the store as configured.">Last what-if: max_probes ${fmt(whatIf.data.max_probes)}, overlap@10 ${pct(ov10(whatIf.data))}, ${ago(whatIf.recorded_at_ms)}</span>` : ''}
        <span title="${esc(vt('rb_state'))}">Last rebuild: ${rebuildsDone()[0] ? ago(rebuildsDone()[0].recorded_at_ms) : 'none recorded'}</span>
      </div>
    </div>

    <div class="admin-grid">
      <div class="admin-card">
        <div class="admin-card-title" title="Searches sampled queries twice: with this store's max_probes, and reading every posting. No embedding calls. Costs about sample × (search + full read), one query at a time.">RUN A RECALL CHECK</div>
        <div class="vops-form">
          <label title="${esc(vt('sampled'))}">Queries <input id="vops-sample" type="number" min="1" max="${vops.server?.recall_check?.max_sample ?? 1000}" value="100"></label>
          <label title="${esc(vt('seed'))}">Seed <input id="vops-seed" type="number" min="0" value="${seed}"></label>
          <label title="${esc(vt('min_overlap'))}">Threshold <input id="vops-min-overlap" type="number" min="0" max="1" step="0.01" value="${vops.server?.recall_check?.default_min_overlap ?? 0.95}"></label>
          <label title="${esc(vt('min_probes'))} Empty: the store's.">Min probes <input id="vops-minp" type="number" min="1" placeholder="${settings?.search?.min_probes ?? ''}"></label>
          <label title="${esc(vt('max_probes'))} Empty: the store's.">Max probes <input id="vops-maxp" type="number" min="1" placeholder="${settings?.search?.max_probes ?? ''}"></label>
        </div>
        <div class="text-muted vops-note">Estimated time: ${estimateCheckCost()}. Queries come from the query cache (real searches);
          with fewer than ${vops.server?.recall_check?.min_cached_queries ?? 20} cached, stored chunks are used, which are a weaker signal.</div>
        <button class="btn btn-accent" id="vops-check-btn" onclick="runVopsCheck()" ${vops.checking ? 'disabled' : ''}>
          ${vops.checking ? 'Checking…' : '▶ Run recall check'}</button>
      </div>

      <div class="admin-card">
        <div class="admin-card-title" title="Re-cluster the store's partition from its stored codes: k-means over every chunk, each moved to its nearest new posting. No embedding calls, no re-encoding. Searches and writes continue.">REBUILD THE PARTITION</div>
        <div class="text-muted vops-note">Fits new centres on everything stored now and moves every chunk once. Helps when searches read a
          small share of the store and the centres chosen one split at a time fit badly. It does <b>not</b> re-embed: it raises
          centre drift. To re-embed, use Reindex All on the Overview sub-tab.</div>
        <div class="vops-form">
          <label title="${esc(vt('rb_requested'))}">Postings <input id="vops-rb-postings" type="number" min="1" placeholder="${fmt(p.postings)} (as now)"></label>
        </div>
        <button class="btn btn-danger" onclick="confirmVopsRebuild()" ${rb?.state === 'running' ? 'disabled' : ''}>
          ${rb?.state === 'running' ? 'Rebuild running…' : '⟲ Rebuild…'}</button>
        ${renderRebuildStatus(rb)}
      </div>
    </div>

    ${shown ? renderCheckResult(shown, `${vops.lastCheck ? 'Result of the check just run' : `Last recorded check (${ago(latest.recorded_at_ms)})`}${shown.max_probes !== maxProbes ? ` — what-if at max_probes ${fmt(shown.max_probes)}` : ''}`) : ''}

  `;
}

function estimateCheckCost() {
  const lc = checks()[0]?.data;
  if (!lc) return 'unknown until the first check (300 queries took ~2 s on a 23k-chunk store, ~10 s on 173k)';
  const per = (lc.search_ms ?? 0) + (lc.full_read_ms ?? 0);
  return `about ${durMs(per * 100)} per 100 queries (from the last check)`;
}

function renderRebuildStatus(rb) {
  if (!rb) {
    const last = rebuildsDone()[0];
    return `<div class="text-muted vops-note" title="${esc(vt('rb_state'))}">No rebuild since the server started${last ? `; the last recorded one finished ${esc(ago(last.recorded_at_ms))} (see History)` : ''}.</div>`;
  }
  const r = rb.report ?? {};
  const stCls = rb.state === 'done' ? 'good' : rb.state === 'failed' ? 'bad' : 'warn';
  const took = rb.finished_at_ms ? fmtDuration(Math.round((rb.finished_at_ms - rb.started_at_ms) / 1000)) : '—';
  return `<div class="vops-subcard">
    ${vrow('State', esc(rb.state), stCls, vt('rb_state'))}
    ${vrow('Started', `${when(rb.started_at_ms)}`, '', 'When the last rebuild started.')}
    ${vrow('Finished', `${when(rb.finished_at_ms)} (${took})`, '', 'When it ended, and how long it took.')}
    ${vrow('Postings requested', rb.postings_requested == null ? 'as active' : fmt(rb.postings_requested), '', vt('rb_requested'))}
    ${rb.report ? `
      ${vrow('Postings before', fmt(r.postings_before), '', vt('rb_before'))}
      ${vrow('Postings fitted', fmt(r.postings_fitted), '', vt('rb_fitted'))}
      ${vrow('Postings after', fmt(r.postings_after), '', vt('rb_after'))}
      ${vrow('Chunks', fmt(r.chunks), '', vt('rb_chunks'))}
      ${vrow('k-means iterations', fmt(r.iterations), '', vt('rb_iterations'))}
      ${vrow('Chunks moved', fmt(r.chunks_moved), '', vt('rb_moved'))}` : ''}
    ${rb.error ? vrow('Error', esc(rb.error), 'bad', 'Why it failed.') : ''}
  </div>`;
}

function overlapBars(d) {
  return `<div class="vops-bars">${(d.overlap ?? []).map(o => {
    const v = o.mean ?? 0;
    const color = v >= (d.min_overlap ?? 0.95) ? 'var(--success)' : v >= 0.8 ? 'var(--warning)' : 'var(--error)';
    return `<div class="vops-bar" title="${esc(`Overlap@${o.k}: ${pct(v)} of a full read's top ${o.k} found by the normal search.`)}">
      <div class="vops-bar-label">@${o.k}</div>
      <div class="progress-wrap" style="height:10px"><div class="progress-bar" style="width:${Math.min(v * 100, 100)}%;background:${color}"></div></div>
      <div class="vops-bar-val">${pct(v)}</div></div>`;
  }).join('')}</div>`;
}

function renderCheckResult(d, title) {
  const vCls = d.verdict === 'below_target' ? 'warn' : d.verdict === 'empty' ? '' : 'good';
  return `<div class="admin-card vops-wide">
    <div class="admin-card-title" title="${esc(vt('overlap'))}">${esc(title.toUpperCase())}</div>
    <div class="vops-check-cols">
      <div>${overlapBars(d)}</div>
      <div>
        ${vrow('Verdict', esc(d.verdict), vCls, vt('verdict'))}
        ${vrow('Query source', esc(d.query_source ?? '—'), d.query_source === 'stored_chunks' ? 'warn' : '', vt('query_source'))}
        ${vrow('Seed', d.seed ?? '—', '', vt('seed'))}
        ${vrow('Queries', fmt(d.sampled), '', vt('sampled'))}
        ${vrow('Threshold', pct(d.min_overlap, 0), '', vt('min_overlap'))}
        ${vrow('Overlap@10, worst tenth', pct(d.overlap_at_10_p10, 0), '', vt('overlap_p10'))}
        ${vrow('Max probes', fmt(d.max_probes), '', vt('max_probes_used'))}
        ${vrow('Read per search', pct(d.read_share), '', vt('read_share'))}
        ${vrow('Postings probed', d.probes_mean?.toFixed(1) ?? '—', '', vt('probes_mean'))}
        ${vrow('Store', `${fmt(d.entries)} entries, ${fmt(d.postings)} postings`, '', 'The store when the check ran.')}
        ${vrow('Reference is a full read', d.reference_is_full_read ? 'yes' : 'no (capped)', d.reference_is_full_read ? '' : 'warn', vt('reference_full'))}
        ${vrow('Reference read', pct(d.reference_share), '', vt('reference_share'))}
        ${vrow('Search / full read', `${durMs(d.search_ms)} / ${durMs(d.full_read_ms)}`, '', `${vt('search_ms')} ${vt('full_read_ms')}`)}
        ${vrow('Check took', durMs(d.elapsed_ms), '', vt('elapsed_ms'))}
      </div>
    </div>
  </div>`;
}

async function runVopsCheck() {
  const v = (id) => document.getElementById(id)?.value?.trim();
  vops.checking = true;
  renderVopsBody();
  try {
    const opts = { sample: v('vops-sample'), seed: v('vops-seed'), min_overlap: v('vops-min-overlap'),
      min_probes: v('vops-minp'), max_probes: v('vops-maxp') };
    const ns = vops.ns;
    vops._form = opts;
    const r = await Api.vectorRecallCheck(ns, opts);
    if (ns !== vops.ns) return;
    vops.lastCheck = r;
    toast(`Recall check: ${r.verdict}, overlap@10 ${pct(ov10(r))}`);
    const h = await Api.vectorHistory(ns, null, 1000);
    vops.history = h.records ?? [];
  } catch (e) {
    toast(`Recall check failed: ${e.message}`, 'error', 6000);
  } finally {
    vops.checking = false;
    renderVopsBody();
    restoreVopsForm();
  }
}

function restoreVopsForm() {
  const f = vops._form;
  if (!f) return;
  const set = (id, val) => { const el = document.getElementById(id); if (el && val) el.value = val; };
  set('vops-sample', f.sample); set('vops-seed', f.seed); set('vops-min-overlap', f.min_overlap);
  set('vops-minp', f.min_probes); set('vops-maxp', f.max_probes);
}

function confirmVopsRebuild() {
  const p = vops.partition ?? {};
  const want = document.getElementById('vops-rb-postings')?.value?.trim();
  const lc = checks()[0];
  openModal(`
    <h3 style="margin-bottom:12px">Rebuild the partition of ${esc(vops.ns)}?</h3>
    <ul class="vops-modal-list">
      <li>k-means fits ${want ? fmt(Number(want)) : `${fmt(p.postings)} (as now)`} postings on the codes of all ${fmt(p.chunks)} stored chunks (the original embeddings are not stored), then every chunk moves to its nearest new posting.</li>
      <li>No embedding calls and no re-encoding: centre drift will <b>rise</b>.</li>
      <li>Searches and writes continue. Measured: about 7 s for 23k chunks, 150 s for 173k, on 2 threads.</li>
      <li>${lc ? `Your last recall check used seed ${lc.data.seed ?? '—'} and max_probes ${fmt(lc.data.max_probes)}: run it again with the same values afterwards to see what the rebuild gained.`
              : 'Run a recall check first, so you can compare before and after.'}</li>
    </ul>
    <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:16px">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="doVopsRebuild(${want ? Number(want) : 'null'})">⟲ Rebuild</button>
    </div>`);
}

async function doVopsRebuild(postings) {
  closeModal();
  try {
    await Api.vectorRebuild(vops.ns, postings);
    toast('Rebuild started — job partition_rebuild (cancel it in Admin → Lifecycle until its k-means ends)');
    await loadVectorOps();
    startRebuildPoll();
  } catch (e) {
    toast(`Rebuild refused: ${e.message}`, 'error', 6000);
  }
}

function startRebuildPoll() {
  if (vops.rebuildPoll) return;
  vops.rebuildPoll = setInterval(async () => {
    try {
      const p = await Api.vectorPartition(vops.ns, false);
      vops.partition = p;
      if (p.rebuild?.state !== 'running') {
        clearInterval(vops.rebuildPoll);
        vops.rebuildPoll = null;
        toast(`Rebuild ${p.rebuild?.state}${p.rebuild?.error ? `: ${p.rebuild.error}` : ''}`, p.rebuild?.state === 'done' ? 'success' : 'error');
        loadStores(); // the store leaves index_maintenance
        const h = await Api.vectorHistory(vops.ns, null, 1000);
        vops.history = h.records ?? [];
      }
      if (state.activeTab === 'admin' && state.adminTab === 'vector') renderVopsBody();
    } catch { /* keep polling */ }
  }, 2000);
}

// ── Partition sub-tab ────────────────────────────────────────────────────────
// The server bins the live postings by size (`size_histogram`), so the chart
// never fetches every posting.
function sizeHistogram(p) {
  const hist = p.size_histogram;
  if (!hist?.counts?.length) return '<div class="text-muted vops-note">No posting sizes yet.</div>';
  const split = p.split_limit ?? 0, merge = p.merge_limit ?? 0;
  const bins = hist.counts, nb = bins.length, w = hist.bin_width;
  const top = Math.max(...bins, 1);
  const mark = (v, label, cls) => `<div class="vops-hist-mark ${cls}" style="left:${(v / (nb * w)) * 100}%" title="${esc(label)}"><span>${esc(label)}</span></div>`;
  return `<div class="vops-hist" title="Live postings by size (chunks). Most should sit between the merge and split limits.">
    ${bins.map((b, i) => `<div class="vops-hist-bar" style="height:${(b / top) * 100}%" title="${i * w}–${(i + 1) * w - 1} chunks: ${b} posting(s)"></div>`).join('')}
    ${mark(merge, `merge ≤ ${merge}`, 'merge')}${mark(p.target_posting_size ?? 0, `target ${p.target_posting_size}`, 'target')}${mark(split, `split > ${split}`, 'split')}
  </div><div class="vops-hist-axis"><span>0</span><span>${fmt(nb * w)} chunks</span></div>`;
}

function renderVopsPartition() {
  const p = vops.partition;
  if (!p) return '<div class="spinner"></div>';
  const m = p.maintenance ?? {};
  const [p10, p50, p90, pmax] = p.size_p10_p50_p90_max ?? [];
  const c = vops.corruption ?? {};
  const moves = (m.reassign_moves ?? 0) + (m.drain_moves ?? 0);
  return `
    <div class="text-muted vops-note">From memory: cheap to refresh. Maintenance counters count since the partition loaded (server start or the store's first use).</div>
    <div class="admin-grid">
      <div class="admin-card">
        <div class="admin-card-title" title="How the store's vectors are partitioned into postings (IVF clusters).">SIZE AND SHAPE</div>
        ${vrow('Postings (K)', fmt(p.postings), '', vt('postings'))}
        ${vrow('Retired postings', fmt(p.retired), '', vt('retired'))}
        ${vrow('Centres', fmt(p.centres), '', vt('centres'))}
        ${vrow('Entries', fmt(p.entries), '', vt('entries'))}
        ${vrow('Chunks', fmt(p.chunks), '', vt('chunks'))}
        ${vrow('Chunks per posting p10 / p50 / p90', `${fmt(p10)} / ${fmt(p50)} / ${fmt(p90)}`, '', vt('sizes'))}
        ${vrow('Largest posting', fmt(pmax), pmax > (p.split_limit ?? Infinity) ? 'warn' : '', `${vt('sizes')} Above the split limit means a split is pending or was refused (a split whose smaller half would merge straight back is refused).`)}
        ${vrow('Target posting size', fmt(p.target_posting_size), '', vt('target'))}
        ${vrow('Split limit', `> ${fmt(p.split_limit)}`, '', vt('split_limit'))}
        ${vrow('Merge limit', `≤ ${fmt(p.merge_limit)}`, '', vt('merge_limit'))}
        ${vrow('Splits (all time)', fmt(p.splits), '', vt('splits_total'))}
      </div>
      <div class="admin-card">
        <div class="admin-card-title" title="What partition maintenance did since the partition loaded. In-memory, reset on restart.">MAINTENANCE SINCE LOAD</div>
        ${vrow('Splits', fmt(m.splits), '', vt('m_splits'))}
        ${vrow('Merges', fmt(m.merges), '', vt('m_merges'))}
        ${vrow('Reassignment passes', fmt(m.reassigns), '', vt('m_reassigns'))}
        ${vrow('Reassign candidates', fmt(m.reassign_candidates), '', vt('m_reassign_candidates'))}
        ${vrow('Reassign moves', fmt(m.reassign_moves), '', vt('m_reassign_moves'))}
        ${vrow('Drain moves', fmt(m.drain_moves), '', vt('m_drain_moves'))}
        ${vrow('Chunk moves (maintenance)', fmt(moves), '', vt('m_moves_total'))}
        ${vrow('Rebuilds', fmt(m.rebuilds), '', vt('m_rebuilds'))}
        ${vrow('Rebuild moves', fmt(m.rebuild_moves), '', vt('m_rebuild_moves'))}
      </div>
      <div class="admin-card">
        <div class="admin-card-title" title="Signs that something needs attention.">HEALTH</div>
        ${vrow('Unfinished operations', fmt(p.unfinished_operations), (p.unfinished_operations ?? 0) > 0 ? 'warn' : 'good', vt('unfinished'))}
        ${vrow('Corrupt Pass-1 entries skipped', fmt(c.sparse_corrupt_skipped), (c.sparse_corrupt_skipped ?? 0) > 0 ? 'bad' : 'good', vt('c_sparse'))}
        ${vrow('Corrupt Pass-2 entries skipped', fmt(c.dense_corrupt_skipped), (c.dense_corrupt_skipped ?? 0) > 0 ? 'bad' : 'good', vt('c_dense'))}
        ${vrow('Corrupt entries, total', fmt(c.total_corrupt_skipped), (c.total_corrupt_skipped ?? 0) > 0 ? 'bad' : 'good', vt('c_total'))}
      </div>
      <div class="admin-card">
        <div class="admin-card-title" title="${esc(vt('rb_state'))}">LAST REBUILD (SINCE SERVER START)</div>
        ${renderRebuildStatus(p.rebuild)}
      </div>
    </div>
    <div class="admin-card vops-wide">
      <div class="admin-card-title" title="Every live posting by size, with the merge limit, target and split limit marked.">POSTING SIZE DISTRIBUTION</div>
      ${sizeHistogram(p)}
    </div>`;
}

// ── Code metrics sub-tab ─────────────────────────────────────────────────────
function renderVopsCodes() {
  const recs = codeRecords();
  const latest = recs[0];
  const c = latest?.data?.codes;
  const cand = latest?.data?.reencode_candidates ?? [];
  return `
    <div class="admin-card vops-wide vops-explain">
      <div class="admin-card-title">WHAT THESE MEASURE, AND WHAT THEY DO NOT</div>
      ${explainDrift()}
      ${explainRebuild()}
      ${explainCompare()}
      <p><b>Notes: why these are measured, and what to do about them.</b></p>
      <ul>
        <li>These metrics show how far chunks have moved from the centres their codes were written against. They keep that
          separate from how well the postings are arranged, which is what a rebuild changes and the recall check measures.</li>
        <li>In tests, chunks that had moved did not reduce recall or ranking quality, and recall still rose after a rebuild even
          though drift went up. No drift level is known to cause harm, so there is no threshold to act on. Use these numbers to
          keep an eye on the index.</li>
        <li>If you want to lower drift, re-embed the store (vector reindex-all). It writes every code again against the centre of
          the posting its chunk is in now, which brings drift back close to 0. Re-embedding calls the embedding service for every
          document, so it takes far longer than a rebuild.</li>
        <li>The re-encode candidates below are the postings with the highest drift: the ones where rewriting codes would change the
          most.</li>
        <li>To decide whether a rebuild would help, and to measure what it gained, use the ${vopsTabLink('decision', 'Rebuild')}
          tab.</li>
      </ul>
      <p class="text-muted">Computing them reads every chunk code of the store (seconds on large stores). Each computation is
        recorded in the history, so the latest values below need no recomputation.</p>
      <button class="btn btn-accent" onclick="computeVopsCodes()" ${vops.computingCodes ? 'disabled' : ''}>
        ${vops.computingCodes ? 'Reading codes…' : '▶ Compute code metrics now'}</button>
    </div>
    ${c ? `
    <div class="admin-grid">
      <div class="admin-card">
        <div class="admin-card-title" title="Entry-weighted means over the store's live postings.">CODE METRICS (${esc(ago(latest.recorded_at_ms))})</div>
        ${vrow('Centre drift, mean', num3(c.drift_mean), '', vt('drift_mean'))}
        ${vrow('Centre drift, p90', num3(c.drift_p90), '', vt('drift_p90'))}
        ${vrow('Foreign share', pct(c.foreign_share), '', vt('foreign'))}
        ${vrow('Zero-centre share', pct(c.zero_centre_share), '', vt('zero_centre'))}
        ${vrow('Error band, mean', num3(c.error_band_mean), '', vt('error_band'))}
        ${vrow('Recorded', when(latest.recorded_at_ms), '', 'When these were computed.')}
      </div>
      <div class="admin-card">
        <div class="admin-card-title" title="${esc(vt('reencode'))}">RE-ENCODE CANDIDATES</div>
        <div class="text-muted vops-note">${esc(vt('reencode'))}</div>
        <div class="vops-chips">${cand.length ? cand.map(id => `<span class="vops-chip" title="Posting ${id}">${id}</span>`).join('') : '—'}</div>
        <button class="btn btn-secondary btn-sm" onclick="vops.postings={...vops.postings,sort:'drift',order:'desc',codes:true,stack:[null],idx:0,data:null};switchVopsTab('postings')">
          Show postings by drift</button>
      </div>
    </div>` : '<div class="text-muted vops-note">Not computed yet for this store.</div>'}
    ${recs.length > 1 ? `
    <div class="admin-card vops-wide">
      <div class="admin-card-title" title="Every recorded code-metrics computation, newest first. A rebuild shows as a jump in drift and foreign share.">TREND</div>
      <div class="tbl-wrap"><table class="tbl">
        <thead><tr><th title="When the code metrics were computed (your local time).">When</th><th title="${esc(vt('drift_mean'))}">Drift mean</th><th title="${esc(vt('drift_p90'))}">Drift p90</th>
          <th title="${esc(vt('foreign'))}">Foreign</th><th title="${esc(vt('zero_centre'))}">Zero-centre</th><th title="${esc(vt('error_band'))}">Error band</th>
          <th title="${esc(vt('postings'))}">Postings</th><th title="${esc(vt('chunks'))}">Chunks</th></tr></thead>
        <tbody>${recs.map(r => { const k = r.data.codes ?? {}; return `<tr><td>${when(r.recorded_at_ms)}</td><td>${num3(k.drift_mean)}</td>
          <td>${num3(k.drift_p90)}</td><td>${pct(k.foreign_share)}</td><td>${pct(k.zero_centre_share)}</td><td>${num3(k.error_band_mean)}</td>
          <td>${fmt(r.data.postings)}</td><td>${fmt(r.data.chunks)}</td></tr>`; }).join('')}</tbody>
      </table></div>
    </div>` : ''}`;
}

async function computeVopsCodes() {
  vops.computingCodes = true;
  renderVopsBody();
  try {
    const ns = vops.ns;
    await Api.vectorPartition(ns, true);
    const h = await Api.vectorHistory(ns, null, 1000);
    if (ns === vops.ns) {
      vops.history = h.records ?? [];
      // Code-sorted pages are served from the pass just run: reload them.
      vops.postings = { ...vops.postings, stack: [null], idx: 0, data: null, next: null };
      vops.centres = { ...vops.centres, stack: [null], idx: 0, data: null, next: null };
    }
    toast('Code metrics computed');
  } catch (e) {
    toast(`Code metrics failed: ${e.message}`, 'error', 6000);
  } finally {
    vops.computingCodes = false;
    renderVopsBody();
  }
}

// ── Postings sub-tab ─────────────────────────────────────────────────────────
async function loadVopsPostings() {
  const st = vops.postings;
  try {
    const r = await Api.vectorPostings(vops.ns, { sort: st.sort, order: st.order, state: st.state, codes: st.codes, limit: st.limit, cursor: st.stack[st.idx] });
    st.data = r;
    st.next = r.next_cursor ?? null;
    if (st.codes || st.sort === 'drift') {
      const h = await Api.vectorHistory(vops.ns, null, 1000);
      vops.history = h.records ?? [];
    }
  } catch (e) {
    st.data = { error: e.message };
  }
  if (vops.sub === 'postings') renderVopsBody();
}

function setVopsPostings(changes) {
  Object.assign(vops.postings, changes, { stack: [null], idx: 0, data: null });
  renderVopsBody();
  loadVopsPostings();
}
function vopsPostingsPage(dir) {
  const st = vops.postings;
  if (dir > 0 && st.next) { st.stack = st.stack.slice(0, st.idx + 1); st.stack.push(st.next); st.idx++; }
  if (dir < 0 && st.idx > 0) st.idx--;
  st.data = null;
  renderVopsBody();
  loadVopsPostings();
}

// Where a page's code metrics came from: read for this page (`page`), or the
// store's last code-metrics pass (`pass`), which a new compute on the
// Code metrics tab replaces.
function vopsCodesNote(ms, from) {
  if (!ms) return '';
  return from === 'page'
    ? `<div class="text-muted vops-note">Code metrics read for this page's postings, ${esc(when(ms))}.</div>`
    : `<div class="text-muted vops-note">Code metrics from the store's last code-metrics pass, ${esc(when(ms))}. Postings created since have none (they sort last). Use <b>Compute code metrics now</b> on the Code metrics tab to refresh.</div>`;
}

function renderVopsPostings() {
  const st = vops.postings;
  const d = st.data;
  const codes = st.codes || st.sort === 'drift';
  const split = vops.partition?.split_limit ?? 0;
  const head = `
    <div class="vops-form vops-postings-ctl">
      <label title="Order of the rows.">Sort <select onchange="setVopsPostings({sort:this.value})">
        ${['id', 'entries', 'chunks', 'drift'].map(s => `<option ${s === st.sort ? 'selected' : ''}>${s}</option>`).join('')}</select></label>
      <label>Order <select onchange="setVopsPostings({order:this.value})">
        ${['asc', 'desc'].map(s => `<option ${s === st.order ? 'selected' : ''}>${s}</option>`).join('')}</select></label>
      <label title="Only postings in this state. Retired postings are empty records kept for the split/merge lineage.">State <select onchange="setVopsPostings({state:this.value})">
        ${[['', 'all'], ['active', 'active'], ['draining', 'draining'], ['retired', 'retired']].map(([v, l]) => `<option value="${v}" ${v === st.state ? 'selected' : ''}>${l}</option>`).join('')}</select></label>
      <label title="Rows per page (at most 10,000).">Rows <input type="number" min="1" max="10000" value="${st.limit}" onchange="setVopsPostings({limit:this.value})"></label>
      <label title="Add each posting's code metrics. Sorted by id, entries or chunks: reads only this page's codes. Sorted by drift (which implies it): from the store's last code-metrics pass, computed once if there is none."><input type="checkbox" ${codes ? 'checked' : ''} onchange="setVopsPostings({codes:this.checked})"> Code metrics</label>
    </div>`;
  if (!d) return head + '<div class="spinner"></div>';
  if (d.error) return head + `<div class="alert alert-error">${esc(d.error)}</div>`;
  const rows = d.results ?? [];
  return head + `
    <div class="text-muted vops-note">${fmt(d.postings)} live postings, ${fmt(d.entries)} entries, ${fmt(d.chunks)} chunks${st.state ? `; ${fmt(d.matched ?? rows.length)} ${esc(st.state)} shown` : ''}. Retired postings are kept as the parents of the split/merge tree; they hold nothing.</div>
    ${codes ? vopsCodesNote(d.codes_computed_at_ms, st.sort === 'drift' ? 'pass' : 'page') : ''}
    <div class="tbl-wrap"><table class="tbl">
      <thead><tr>
        <th title="The posting's id (its key prefix).">Posting</th>
        <th title="active: searched and written to. draining: being emptied by a split, merge or rebuild. retired: empty record.">State</th>
        <th title="The centre new codes in this posting are encoded against.">Centre</th>
        <th title="The posting it was split from or merged out of.">Parent</th>
        <th title="root (the first posting), split, rebuild, or seed (a store created before partitions grew by themselves).">Created by</th>
        <th title="${esc(vt('entries'))}">Entries</th>
        <th title="${esc(vt('chunks'))}">Chunks</th>
        <th title="Chunks against the split limit (full bar = at the split limit).">Size</th>
        ${codes ? `<th title="${esc(vt('foreign'))}">Foreign</th><th title="${esc(vt('zero_centre'))}">Zero-centre</th>
          <th title="${esc(vt('drift_mean'))}">Drift mean</th><th title="${esc(vt('drift_p90'))}">Drift p90</th><th title="${esc(vt('error_band'))}">Error band</th>` : ''}
      </tr></thead>
      <tbody>${rows.map(r => {
        const k = r.codes ?? {};
        const fill = split ? Math.min(r.chunks / split, 1) : 0;
        return `<tr class="${r.state === 'retired' ? 'text-muted' : ''}">
          <td>${r.posting_id}</td><td>${esc(r.state)}</td><td>${r.centre_id}</td><td>${r.parent_id ?? '—'}</td><td>${esc(r.created_by)}</td>
          <td>${fmt(r.entries)}</td><td>${fmt(r.chunks)}</td>
          <td style="min-width:90px"><div class="progress-wrap" style="height:8px"><div class="progress-bar" style="width:${fill * 100}%;background:${r.chunks > split ? 'var(--warning)' : 'var(--accent)'}"></div></div></td>
          ${codes ? `<td>${pct(k.foreign_share, 0)}</td><td>${pct(k.zero_centre_share, 0)}</td><td>${num3(k.drift_mean)}</td><td>${num3(k.drift_p90)}</td><td>${num3(k.error_band_mean)}</td>` : ''}
        </tr>`; }).join('')}</tbody>
    </table></div>
    <div class="vops-pager">
      <button class="btn btn-secondary btn-sm" onclick="vopsPostingsPage(-1)" ${st.idx === 0 ? 'disabled' : ''}>← Prev</button>
      <span class="text-muted">Page ${st.idx + 1}</span>
      <button class="btn btn-secondary btn-sm" onclick="vopsPostingsPage(1)" ${st.next ? '' : 'disabled'}>Next →</button>
    </div>`;
}

// ── Centres sub-tab ──────────────────────────────────────────────────────────
// Metadata only: the centre vectors themselves are never fetched.
async function loadVopsCentres() {
  const st = vops.centres;
  try {
    const r = await Api.vectorCentres(vops.ns, { sort: st.sort, order: st.order, state: st.state, codes: st.codes, limit: st.limit, cursor: st.stack[st.idx] });
    st.data = r;
    st.next = r.next_cursor ?? null;
  } catch (e) {
    st.data = { error: e.message };
  }
  if (vops.sub === 'centres') renderVopsBody();
}

function setVopsCentres(changes) {
  Object.assign(vops.centres, changes, { stack: [null], idx: 0, data: null });
  renderVopsBody();
  loadVopsCentres();
}
function vopsCentresPage(dir) {
  const st = vops.centres;
  if (dir > 0 && st.next) { st.stack = st.stack.slice(0, st.idx + 1); st.stack.push(st.next); st.idx++; }
  if (dir < 0 && st.idx > 0) st.idx--;
  st.data = null;
  renderVopsBody();
  loadVopsCentres();
}

function renderVopsCentres() {
  const st = vops.centres;
  const d = st.data;
  const codes = st.codes || st.sort === 'codes';
  const head = `
    <div class="vops-form vops-postings-ctl">
      <label title="Order of the rows.">Sort <select onchange="setVopsCentres({sort:this.value})">
        ${['id', 'codes', 'postings'].map(s => `<option ${s === st.sort ? 'selected' : ''}>${s}</option>`).join('')}</select></label>
      <label>Order <select onchange="setVopsCentres({order:this.value})">
        ${['asc', 'desc'].map(s => `<option ${s === st.order ? 'selected' : ''}>${s}</option>`).join('')}</select></label>
      <label title="Only centres whose postings are in this state (the most live one when several name it). none: no posting names it.">State <select onchange="setVopsCentres({state:this.value})">
        ${[['', 'all'], ['active', 'active'], ['draining', 'draining'], ['retired', 'retired'], ['none', 'none']].map(([v, l]) => `<option value="${v}" ${v === st.state ? 'selected' : ''}>${l}</option>`).join('')}</select></label>
      <label title="Rows per page (at most 10,000).">Rows <input type="number" min="1" max="10000" value="${st.limit}" onchange="setVopsCentres({limit:this.value})"></label>
      <label title="Count the chunk codes still encoded against each centre, from the store's last code-metrics pass (computed once if there is none: it reads every chunk code). Sorting by codes implies it."><input type="checkbox" ${codes ? 'checked' : ''} onchange="setVopsCentres({codes:this.checked})"> Code counts</label>
    </div>`;
  if (!d) return head + '<div class="spinner"></div>';
  if (d.error) return head + `<div class="alert alert-error">${esc(d.error)}</div>`;
  const rows = d.results ?? [];
  const bs = d.by_state ?? {};
  const states = ['active', 'draining', 'retired', 'none'].filter(k => bs[k]).map(k => `${fmt(bs[k])} ${k}`).join(', ');
  return head + `
    <div class="text-muted vops-note">${fmt(d.centres)} centres (${states || 'none'})${st.state ? `; ${fmt(d.matched ?? rows.length)} ${esc(st.state)} shown` : ''}.
      A chunk code keeps the centre it was encoded against when a split or rebuild moves it, so a retired posting's centre stays in use until those documents are re-embedded or deleted.
      ${d.unused != null ? `<b>${fmt(d.unused)}</b> centre${d.unused === 1 ? '' : 's'} no live posting names and no code uses (could be reclaimed).` : 'Tick Code counts to see which centres are still in use.'}</div>
    ${codes ? vopsCodesNote(d.codes_computed_at_ms, 'pass') : ''}
    <div class="tbl-wrap"><table class="tbl">
      <thead><tr>
        <th title="The centre's id: what chunk codes store as centre_id.">Centre</th>
        <th title="State of the posting(s) that name this centre as theirs (the most live one). none: no posting names it.">State</th>
        <th title="Postings that encode new chunks against this centre (usually one).">Posting</th>
        <th title="How that posting was created: root, split, rebuild or seed.">Created by</th>
        <th title="Euclidean length of the centre vector. 0 is the zero centre of a store's first (root) posting.">Norm</th>
        ${codes ? `<th title="Chunk codes encoded against this centre. 0 on a retired centre: nothing decodes against it any more.">Codes</th>
          <th title="Live postings those codes are filed under (they move with splits and rebuilds; the centre does not).">Held in postings</th>` : ''}
      </tr></thead>
      <tbody>${rows.map(r => {
        const dead = codes && r.codes === 0 && (r.state === 'retired' || r.state === 'none');
        return `<tr class="${r.state === 'retired' || r.state === 'none' ? 'text-muted' : ''}">
          <td>${r.centre_id}</td><td>${esc(r.state)}</td><td>${r.postings.length ? r.postings.join(', ') : '—'}</td><td>${esc(r.created_by)}</td>
          <td>${num3(r.norm)}</td>
          ${codes ? `<td>${dead ? '<span class="stat-val warn" title="No code uses it: reclaimable">0</span>' : fmt(r.codes)}</td><td>${fmt(r.code_postings)}</td>` : ''}
        </tr>`; }).join('')}</tbody>
    </table></div>
    <div class="vops-pager">
      <button class="btn btn-secondary btn-sm" onclick="vopsCentresPage(-1)" ${st.idx === 0 ? 'disabled' : ''}>← Prev</button>
      <span class="text-muted">Page ${st.idx + 1}</span>
      <button class="btn btn-secondary btn-sm" onclick="vopsCentresPage(1)" ${st.next ? '' : 'disabled'}>Next →</button>
    </div>`;
}

// ── History sub-tab ──────────────────────────────────────────────────────────
function renderVopsHistory() {
  const ttl = vops.historyTtl;
  const timeline = vops.history.filter(r => r.kind === 'recall_check' || r.kind === 'rebuild');
  const codesN = codeRecords().length;
  const cs = checks();
  const deltaFor = (r) => {
    // Overlap@10 change against the previous comparable check (same seed, source, max_probes).
    const i = cs.indexOf(r);
    const prev = cs.slice(i + 1).find(c => sameCheck(c.data, r.data));
    if (!prev) return '';
    const dl = (ov10(r.data) - ov10(prev.data)) * 100;
    return `<span class="${dl >= 1 ? 'vops-up' : dl <= -1 ? 'vops-down' : 'text-muted'}" title="Change in overlap@10 against the previous check with the same seed, query source and max_probes.">${dl >= 0 ? '+' : ''}${dl.toFixed(1)}</span>`;
  };
  return `
    <div class="text-muted vops-note">Recorded recall checks and rebuilds, newest first. Records are kept ${ttl ? fmtDuration(ttl) : '30 days'}
      (server setting partition_history_ttl_secs) and written only when someone runs a check, a code-metrics read or a rebuild.
      Code-metrics records (${codesN}) are on the Code metrics tab.</div>
    ${timeline.length ? `<div class="tbl-wrap"><table class="tbl vops-history">
      <thead><tr>
        <th title="When the check ran or the rebuild finished (your local time).">When</th><th title="A recall check, or a rebuild (its row summarises what it did).">Event</th>
        <th title="${esc(vt('verdict'))}">Verdict</th>
        ${[10, 20, 30, 40, 50, 100].map(k => `<th title="${esc(`Overlap@${k}: of the top ${k} a full read returns, the share the normal search also returned. ${vt('overlap')}`)}">@${k}</th>`).join('')}
        <th title="Change in overlap@10 against the previous check with the same seed, query source and max_probes: what changed in between (e.g. a rebuild) gained or lost.">Δ@10</th>
        <th title="${esc(vt('overlap_p10'))}">p10@10</th>
        <th title="${esc(vt('query_source'))}">Source</th>
        <th title="${esc(vt('seed'))}">Seed</th>
        <th title="${esc(vt('sampled'))}">Queries</th>
        <th title="${esc(vt('max_probes_used'))}">Max probes</th>
        <th title="${esc(vt('read_share'))}">Read</th>
        <th title="${esc(vt('reference_full'))}">Ref</th>
        <th title="${esc(vt('elapsed_ms'))}">Took</th>
      </tr></thead>
      <tbody>${timeline.map(r => {
        if (r.kind === 'rebuild') {
          const d = r.data, rp = d.report ?? {};
          return `<tr class="vops-rebuild-row"><td>${when(r.recorded_at_ms)}</td><td>⟲ Rebuild ${esc(d.state)}</td>
            <td colspan="16">${d.report ? `${fmt(rp.postings_before)} → ${fmt(rp.postings_fitted)} fitted → ${fmt(rp.postings_after)} postings;
              ${fmt(rp.chunks_moved)} of ${fmt(rp.chunks)} chunks moved; ${fmt(rp.iterations)} k-means iterations;
              took ${d.finished_at_ms ? fmtDuration(Math.round((d.finished_at_ms - d.started_at_ms) / 1000)) : '—'}` : esc(d.error ?? '')}</td></tr>`;
        }
        const d = r.data;
        const o = (k) => pct(d.overlap?.find(x => x.k === k)?.mean);
        const vCls = d.verdict === 'below_target' ? 'vops-warn-text' : d.verdict === 'empty' ? '' : 'vops-good-text';
        return `<tr><td>${when(r.recorded_at_ms)}</td><td>Recall check</td><td class="${vCls}">${esc(d.verdict)}</td>
          <td><b>${o(10)}</b></td><td>${o(20)}</td><td>${o(30)}</td><td>${o(40)}</td><td>${o(50)}</td><td>${o(100)}</td>
          <td>${deltaFor(r)}</td><td>${pct(d.overlap_at_10_p10, 0)}</td>
          <td class="${d.query_source === 'stored_chunks' ? 'vops-warn-text' : ''}">${esc(d.query_source === 'cached_queries' ? 'queries' : d.query_source === 'stored_chunks' ? 'chunks' : '—')}</td>
          <td>${d.seed ?? '—'}</td><td>${fmt(d.sampled)}</td><td>${fmt(d.max_probes)}</td><td>${pct(d.read_share, 0)}</td>
          <td>${d.reference_is_full_read ? 'full' : 'capped'}</td><td>${durMs(d.elapsed_ms)}</td></tr>`;
      }).join('')}</tbody>
    </table></div>` : '<div class="text-muted vops-note">No recall checks or rebuilds recorded yet.</div>'}`;
}

// ── Settings sub-tab ─────────────────────────────────────────────────────────
function renderVopsSettings() {
  const s = vopsSettings();
  const srv = vops.server;
  const p = vops.partition ?? {};
  const def = srv?.namespace_defaults ?? {};
  if (!s) return '<div class="text-muted">This store has no vector-index settings.</div>';
  const fmtV = (v) => (v == null ? '—' : typeof v === 'boolean' ? (v ? 'on' : 'off') : typeof v === 'number' ? (Number.isInteger(v) ? fmt(v) : String(+v.toFixed(4))) : esc(String(v)));
  const row = (key, val, dflt, fixed) => {
    const differs = dflt !== undefined && dflt !== null && String(val) !== String(dflt);
    return `<tr><td title="${esc(vt(key))}"><span class="stat-key" title="${esc(vt(key))}">${key}</span></td>
      <td class="${differs ? 'vops-differs' : ''}"><b>${fmtV(val)}</b></td><td>${dflt === undefined ? '' : fmtV(dflt)}</td>
      <td>${fixed}</td><td class="text-muted">${esc(vt(key))}</td></tr>`;
  };
  const group = (title, rows) => `<tr class="vops-group"><td colspan="5">${title}</td></tr>${rows.join('')}`;
  const q = s.quantisation ?? {}, ch = s.chunking ?? {}, se = s.search ?? {}, mt = s.maintenance ?? {};
  const ds = def.search ?? {}, dm = def.maintenance ?? {};
  const srvRow = (key, val) => vrow(key, fmtV(val), '', vt(key));
  return `
    <div class="admin-card vops-wide">
      <div class="admin-card-title vset-card-title" title="This store's own vector-index settings (its schema's vector_index). Values that differ from the server default for new stores are highlighted.">
        <span>THIS STORE: ${esc(vops.ns)}</span>
        <button class="btn btn-xs btn-accent" onclick="showEditVectorSettingsModal('${esc(vops.ns)}')">✎ Edit Search &amp; Maintenance</button>
      </div>
      <div class="tbl-wrap"><table class="tbl vops-settings">
        <thead><tr><th title="The setting's name in the store's schema (vector_index).">Setting</th><th title="This store's value. Highlighted where it differs from the server default.">This store</th><th title="What the server gives a store when it enables semantic search ([semantic_search] defaults).">Server default</th><th title="fixed: set once for the store's life. read-only: chosen by minnal. yes: change with the update_vector_search schema amendment; per request: overridable on one search or check.">Can change?</th><th title="What the setting does.">Meaning</th></tr></thead>
        <tbody>
          ${group('Embedding, chunking and code width', [
            row('embedding_model', s.embedding_model, undefined, 'fixed'),
            row('embedding_dim', s.embedding_dim, undefined, 'fixed'),
            row('window_size', ch.window_size, undefined, 'fixed'),
            row('sliding_size', ch.sliding_size, undefined, 'fixed'),
            row('pass1_bits', q.pass1_bits, undefined, 'fixed')])}
          ${group('Quantisation', [
            row('pass2_bits', q.pass2_bits, undefined, 'read-only'),
            row('pass2_centre', q.pass2_centre, undefined, 'read-only'),
            row('rotation_seed', q.rotation_seed, undefined, 'read-only')])}
          ${group('Search', [
            row('min_probes', se.min_probes, ds.min_probes, 'yes; per request'),
            row('max_probes', se.max_probes, ds.max_probes, 'yes; per request'),
            row('first_pass_top_k', se.first_pass_top_k, ds.first_pass_top_k, 'yes; per request'),
            row('top_k', se.top_k, ds.top_k, 'yes; per request'),
            row('probe_strategy', se.probe_strategy, ds.probe_strategy, 'yes; per request'),
            row('probe_ceiling', se.probe_ceiling, ds.probe_ceiling, 'yes; per request'),
            row('filter_strategy', se.filter_strategy, ds.filter_strategy, 'yes; per request'),
            row('chunk_weight', se.chunk_weight, ds.chunk_weight, 'yes; per request')])}
          ${group('Partition maintenance', [
            row('target_posting_size', mt.target_posting_size, dm.target_posting_size, 'yes'),
            row('split_limit', p.split_limit, dm.split_limit, 'derived (2 × target)'),
            row('merge_limit', p.merge_limit, dm.merge_limit, 'derived'),
            row('reassign_range', mt.reassign_range, dm.reassign_range, 'yes'),
            row('merge_ratio', mt.merge_ratio, dm.merge_ratio, 'yes'),
            row('skip_uncertain_moves', mt.skip_uncertain_moves, dm.skip_uncertain_moves, 'yes'),
            row('split_samples', mt.split_samples, dm.split_samples, 'yes'),
            row('split_init_trials', mt.split_init_trials, dm.split_init_trials, 'yes'),
            row('split_max_iters', mt.split_max_iters, dm.split_max_iters, 'yes'),
            row('split_lambda_factor', mt.split_lambda_factor, dm.split_lambda_factor, 'yes')])}
          ${group('Derived now', [
            row('first_wave_postings', effectiveProbes(s, p.postings ?? 0), undefined, 'derived')])}
        </tbody>
      </table></div>
    </div>
    <div class="admin-card vops-wide">
      <div class="admin-card-title" title="The server's [semantic_search] settings. They apply to every store; change them in the server's config file and restart.">SERVER-WIDE (ALL STORES)</div>
      ${srv ? `<div class="admin-grid" style="margin-bottom:0">
        <div>
          ${srvRow('embedding_service_url', srv.embedding_service_url)}
          ${vrow('supported_models', Object.keys(srv.supported_models ?? {}).length ? esc(Object.entries(srv.supported_models).map(([k, v]) => `${k} (${v})`).join(', ')) : 'any the service serves', '', vt('supported_models'))}
          ${srvRow('embedding_request_timeout_secs', srv.embedding_request_timeout_secs)}
          ${srvRow('embedding_connect_timeout_secs', srv.embedding_connect_timeout_secs)}
          ${srvRow('query_embedding_cache_ttl_secs', srv.query_embedding_cache_ttl_secs)}
          ${srvRow('partition_history_ttl_secs', srv.partition_history_ttl_secs)}
        </div>
        <div>
          ${srvRow('maintenance_threads', srv.maintenance_threads)}
          ${srvRow('rebuild_threads', srv.rebuild_threads)}
          ${srvRow('max_rebuild_threads', srv.max_rebuild_threads)}
          ${srvRow('max_sample', srv.recall_check?.max_sample)}
          ${srvRow('min_cached_queries', srv.recall_check?.min_cached_queries)}
          ${srvRow('max_reference_entries', srv.recall_check?.max_reference_entries)}
          ${srvRow('default_min_overlap', srv.recall_check?.default_min_overlap)}
        </div>
      </div>` : '<div class="text-muted">Server settings unavailable (needs a minnal server with GET /admin/indices/vector/settings).</div>'}
    </div>`;
}
