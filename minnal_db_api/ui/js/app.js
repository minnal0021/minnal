/**
 * app.js — application state, rendering, and event handling.
 */

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  baseUrl:           'http://localhost:8080',
  stores:            [],   // DocStoreSchema[]
  kvStores:          [],   // KvStoreSchema[]
  selectedStore:     null, // DocStoreSchema | KvStoreSchema | null
  selectedStoreType: null, // 'doc' | 'kv' | null
  activeTab:         'schema',

  // Documents / KV sub-tab
  docSubTab:      'get',
  docResult:      null,
  docList:        [],

  // Query sub-tab
  querySubTab:    'predicate',
  queryResults:   [],

  // Admin cached data
  adminStats:     null,
  adminWal:       null,
  adminLsm:       null,
  adminVlog:      null,
  adminTab:       'storage', // 'storage' | 'ops' | 'field' | 'vector'
  adminSys:       null, // /admin/system-stores payload cached during loadStorageStats
  adminRowCounts: {}, // { [namespace]: number }
  opsByNamespace: [],   // NamespaceOpsMetrics[] cached from the by-namespace endpoint

  // Progress polling: { 'ns::field': intervalId }
  progressPolls: {},

  // Last semantic search results (for popup callback)
  _semanticResults: [],

  // Last doc list results (range / query / get — for popup callback)
  _docResults: [],

  // Gap records from the last field-index health load (for the Gap… popup)
  _healthGaps: [],

  // Create-store field rows counter (for unique IDs)
  fieldRowSeq: 0,

  // Cursor-based scan pagination state
  scanCursors: {},   // { [scanId]: { stack: [null, ...], idx: 0 } }
  _nextCursors: {},  // { [scanId]: nextCursor } — written by renderCursorNav, read by scanNext
};

// ── Utilities ─────────────────────────────────────────────────────────────────
function fmt(n) { return n?.toLocaleString() ?? '—'; }
function fmtBytes(b) {
  if (b == null) return '—';
  if (b < 1024)          return b + ' B';
  if (b < 1024 * 1024)   return (b / 1024).toFixed(1) + ' KB';
  if (b < 1024 ** 3)     return (b / 1024 / 1024).toFixed(2) + ' MB';
  return (b / 1024 / 1024 / 1024).toFixed(2) + ' GB';
}
function fmtUptime(s) {
  if (!s && s !== 0) return '';
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}
// The server's limits (minnal `MAX_INDICES`, `MAX_LIST_VALUES`).
const MAX_INDICES     = 10;  // indexed fields per store
const MAX_LIST_VALUES = 64;  // values in one document's array, for an indexed list field

function esc(str) {
  return String(str)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function keyTypeBadge(kt) {
  return `<span class="badge badge-${kt}">${kt}</span>`;
}

/** minnal_db's MAX_STR_KEY_LEN — the cap on str keys in both doc and KV stores. */
const MAX_STR_KEY_LEN = 50;

/** Byte length of a string as the server sees it: the cap counts UTF-8 bytes, not chars. */
function utf8Len(s) {
  return new TextEncoder().encode(s).length;
}

/**
 * Validate a str key for `store` before it reaches the server, so an over-long
 * key fails here instead of after a round trip. Returns an error message, or
 * null when the key is fine or the store is not string-keyed.
 */
function strKeyIssue(store, key) {
  if (store?.key_type !== 'str') return null;
  const len = utf8Len(key);
  if (len === 0) return 'Key must not be empty';
  if (len > MAX_STR_KEY_LEN) {
    return `Key is ${len} UTF-8 bytes — the limit is ${MAX_STR_KEY_LEN}`;
  }
  return null;
}

/**
 * Same cap, applied to a scan prefix: no key can be longer than
 * MAX_STR_KEY_LEN, so a longer prefix matches nothing.
 */
function strPrefixIssue(store, prefix) {
  if (store?.key_type !== 'str') return null;
  const len = utf8Len(prefix);
  if (len > MAX_STR_KEY_LEN) {
    return `Prefix is ${len} UTF-8 bytes — keys are capped at ${MAX_STR_KEY_LEN}, so it cannot match anything`;
  }
  return null;
}

/** Placeholder for a single document ID input, in the store's key format. */
function docIdPlaceholder(s, short) {
  switch (s.key_type) {
    case 'uuid': return short ? 'e.g. 550e8400-...' : 'e.g. 550e8400-e29b-41d4-a716-446655440000';
    case 'str':  return `e.g. acme-corp (1–${MAX_STR_KEY_LEN} UTF-8 bytes)`;
    default:     return 'e.g. 42';
  }
}

/** Placeholder for the inclusive start bound of a document range scan. */
function docRangeStartPlaceholder(s) {
  switch (s.key_type) {
    case 'uuid': return '00000000-0000-...';
    case 'str':  return 'e.g. acme-';
    default:     return '0';
  }
}

/** A field's type as text: `str`, or
 *  `list of str` for a list field (`"list": true` in the schema). */
function fieldTypeLabel(type, list) {
  return list ? `list of ${type}` : type;
}
function fieldTypeBadge(type, list) {
  return `<span class="badge badge-${esc(type)}">${esc(fieldTypeLabel(type, list))}</span>`;
}
const LIST_FIELD_TIP = `The field holds an array of this type, at most ${MAX_LIST_VALUES} values when indexed. Query it with CONTAINS, CONTAINS ANY or CONTAINS ALL.`;
function kvValueTypeBadge(vt) {
  const cls = vt === 'vec_f32' ? 'badge-vec_f32' : `badge-${vt}`;
  return `<span class="badge ${cls}">${vt}</span>`;
}
function isKvStore() {
  return state.selectedStoreType === 'kv';
}

/** Syntax-highlight a JSON value into HTML. */
function prettyJson(obj) {
  const raw = JSON.stringify(obj, null, 2);
  return raw.replace(
    /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
    (m) => {
      let cls = 'json-number';
      if (/^"/.test(m)) cls = /:$/.test(m) ? 'json-key' : 'json-string';
      else if (/true|false/.test(m)) cls = 'json-bool';
      else if (/null/.test(m))       cls = 'json-null';
      return `<span class="${cls}">${esc(m)}</span>`;
    }
  );
}

// ── Toasts ────────────────────────────────────────────────────────────────────
function toast(msg, type = 'success', duration = 3500) {
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.textContent = msg;
  document.getElementById('toast-container').appendChild(el);
  setTimeout(() => el.remove(), duration);
}

// ── Modal ─────────────────────────────────────────────────────────────────────
function openModal(html) {
  document.getElementById('modal-content').innerHTML = html;
  document.getElementById('modal').classList.add('open');
}
function closeModal() {
  document.getElementById('modal').classList.remove('open');
  document.getElementById('modal-content').innerHTML = '';
}
function handleModalOverlayClick(e) {
  if (e.target === document.getElementById('modal')) closeModal();
}

// ── Connection ────────────────────────────────────────────────────────────────

// The API this console came with. The server has the console at ui/ beside the API's
// own paths, so it is the page's address without ui/, wherever that is served.
function ownApiUrl() {
  if (window.location.protocol === 'file:') return 'http://localhost:8080';
  return new URL('..', window.location.href).href.replace(/\/$/, '');
}

// Another server's address is kept for reloads of this browser tab only, so that a new
// tab always opens on the console's own server.
function rememberApiUrl(url) {
  try {
    if (url.replace(/\/$/, '') === ownApiUrl()) sessionStorage.removeItem('minnal_base_url');
    else sessionStorage.setItem('minnal_base_url', url);
  } catch { /* storage is blocked: the address is not kept */ }
}
function rememberedApiUrl() {
  try { return sessionStorage.getItem('minnal_base_url'); } catch { return null; }
}

async function connect() {
  const url = document.getElementById('base-url-input').value.trim();
  if (!url) return;
  state.baseUrl = url;
  Api.setBaseUrl(url);
  rememberApiUrl(url);

  const badge = document.getElementById('health-badge');
  badge.className = 'badge badge-unknown';
  badge.textContent = '● connecting…';

  try {
    const h = await Api.health();
    badge.className = 'badge badge-ok';
    badge.textContent = '● connected';
    document.getElementById('uptime-label').textContent = 'up ' + fmtUptime(h.uptime_s);
  } catch {
    badge.className = 'badge badge-error';
    badge.textContent = '● unreachable';
    document.getElementById('uptime-label').textContent = '';
  }

  await loadStores();
}

// ── Stores ─────────────────────────────────────────────────────────────────────
async function loadStores() {
  // A single /stores list returns both kinds; each entry carries a `store_type`
  // ("doc"/"kv"). Partition locally (falling back to the value_type heuristic for
  // any entry that predates the discriminant).
  let all = [];
  try {
    all = (await Api.listStores()) ?? [];
  } catch (e) {
    toast('Failed to load stores: ' + e?.message, 'error');
  }
  const isKv = s => s.store_type === 'kv' || (s.store_type == null && s.value_type != null);
  state.stores   = all.filter(s => !isKv(s));
  state.kvStores = all.filter(isKv);
  // System namespaces are listed in their own sidebar section. A server that
  // does not serve the endpoint just shows none.
  state.adminSys = await Api.systemStores().catch(() => state.adminSys);

  renderSidebar();

  if (state.selectedStore) {
    const fresh = findStore(state.selectedStore.namespace, state.selectedStoreType);
    state.selectedStore = fresh;
    if (!fresh) state.selectedStoreType = null;
    updateTabLabels();
    renderActiveTab();
  }
}

/** System namespaces as sidebar entries: `namespace` set on both kinds. */
function systemStores() {
  const sys = state.adminSys ?? {};
  return [
    ...(sys.kv_stores  ?? []).map(k => ({ ...k, namespace: k.name, sysKind: 'kv' })),
    ...(sys.doc_stores ?? []).map(d => ({ ...d, sysKind: 'doc' })),
  ].sort((a, b) => a.namespace.localeCompare(b.namespace));
}

/** The store `ns` of kind `type` ('doc' | 'kv' | 'system'), or null. */
function findStore(ns, type) {
  const list = type === 'kv' ? state.kvStores
             : type === 'system' ? systemStores()
             : state.stores;
  return list.find(s => s.namespace === ns) ?? null;
}

function isSystemStore() {
  return state.selectedStoreType === 'system';
}

function renderSidebar() {
  const el = document.getElementById('store-list');
  const hasDoc = state.stores.length > 0;
  const hasKv  = state.kvStores.length > 0;
  const sys    = systemStores();

  const selNs   = state.selectedStore?.namespace;
  const selType = state.selectedStoreType;
  const hasBoth = hasDoc && hasKv;

  // The selected entry carries a clear button: with nothing selected, Admin
  // shows only its all-stores views.
  const item = (s, type, badges) => {
    const active = selType === type && selNs === s.namespace;
    return `
    <div class="store-item ${active ? 'active' : ''} ${type === 'system' ? 'store-item-sys' : ''}"
         onclick="selectStore('${esc(s.namespace)}', '${type}')">
      <span class="store-name">${esc(s.namespace)}</span>
      <span class="store-badges">${badges}${active
        ? `<button class="store-clear" title="Clear the selection" onclick="event.stopPropagation(); clearStoreSelection()">×</button>`
        : ''}</span>
    </div>`;
  };

  const docItems = state.stores.map(s => item(s, 'doc', storeStateBadge(s) + keyTypeBadge(s.key_type))).join('');
  const kvItems  = state.kvStores.map(s => item(s, 'kv',
    `${storeStateBadge(s)}<span class="badge badge-kv">KV</span>${kvValueTypeBadge(s.value_type)}`)).join('');

  let html = '';
  if (!hasDoc && !hasKv) html = '<div class="empty-sidebar">No stores yet</div>';
  else if (hasBoth) html =
    `<div class="store-section-title">Doc</div>${docItems}` +
    `<div class="store-section-title">KV</div>${kvItems}`;
  else html = docItems + kvItems;

  if (sys.length) {
    // Collapsed by default: most sessions never need the engine's own namespaces.
    // A selected system namespace keeps the section open.
    const open = sidebarSystemOpen() || selType === 'system';
    html += `
      <div class="store-section-title store-section-sys" onclick="toggleSidebarSystem()"
           title="The engine's own namespaces (embedding queue, query cache, partition history). Read-only here: they open in Admin.">
        <span>${open ? '▾' : '▸'} System (${sys.length})</span><span>🔒</span>
      </div>
      ${open ? sys.map(s => item(s, 'system', '')).join('') : ''}`;
  }
  el.innerHTML = html;
}

function sidebarSystemOpen() {
  try { return localStorage.getItem('minnal_sidebar_system_open') === '1'; } catch { return false; }
}

function toggleSidebarSystem() {
  try { localStorage.setItem('minnal_sidebar_system_open', sidebarSystemOpen() ? '0' : '1'); } catch { /* per-browser nicety only */ }
  renderSidebar();
}

function selectStore(ns, type = 'doc') {
  state.selectedStoreType = type;
  state.selectedStore = findStore(ns, type);
  updateTabLabels();
  renderSidebar();
  // System namespaces have no schema, documents or queries of their own: they
  // open in Admin.
  if (type === 'system' && state.activeTab !== 'admin') { switchTab('admin'); return; }
  // Admin follows the sidebar: every per-store section shows this store.
  if (state.activeTab === 'admin') { renderAdminTab(); return; }
  if (state.activeTab === 'schema') renderSchemaTab();
  else switchTab(state.activeTab);
}

function clearStoreSelection() {
  state.selectedStore = null;
  state.selectedStoreType = null;
  updateTabLabels();
  renderSidebar();
  renderActiveTab();
}

const SYSTEM_TAB_REASON = 'System namespaces are internal: they have no schema, documents or queries here. See them in Admin.';

function updateTabLabels() {
  const kv = isKvStore();
  const docsBtn = document.querySelector('.tab-btn[data-tab="documents"]');
  if (docsBtn) docsBtn.textContent = kv ? 'KV' : 'Documents';
  const sys = isSystemStore();
  document.querySelectorAll('.tab-btn').forEach(b => {
    const off = sys && b.dataset.tab !== 'admin';
    b.disabled = off;
    b.title = off ? SYSTEM_TAB_REASON : '';
  });
}

// ── Tab switching ─────────────────────────────────────────────────────────────
function switchTab(name) {
  if (isSystemStore() && name !== 'admin') return;
  state.activeTab = name;
  document.querySelectorAll('.tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === name);
  });
  document.querySelectorAll('.tab-panel').forEach(p => {
    p.classList.toggle('active', p.id === `tab-${name}`);
  });
  updateTabLabels();
  renderActiveTab();
}

function renderActiveTab() {
  const t = state.activeTab;
  if      (t === 'schema')    renderSchemaTab();
  else if (t === 'documents') renderDocumentsTab();
  else if (t === 'query')     renderQueryTab();
  else if (t === 'admin')     renderAdminTab();
}

// ── Schema tab ────────────────────────────────────────────────────────────────
function renderSchemaTab() {
  const el = document.getElementById('tab-schema');
  const s  = state.selectedStore;
  if (!s) {
    el.innerHTML = `<div class="welcome">
      <p class="welcome-icon">🗄</p>
      <p>Select a store from the sidebar or create a new one.</p></div>`;
    return;
  }

  if (isKvStore()) { renderKvSchemaTab(el, s); return; }

  const indices       = s.indices ?? [];
  const attrs         = s.attributes ?? [];
  const embedFields   = new Set(s.embedding_fields ?? []);

  const indiceRows = indices.length
    ? indices.map(ix => `
        <tr>
          <td class="text-mono">${esc(ix.field)}</td>
          <td>${fieldTypeBadge(ix.index_type, ix.list)}</td>
          <td>${ix.description ? esc(ix.description) : '<span class="text-muted">—</span>'}</td>
          <td><span class="badge badge-indexed">● Active</span></td>
          <td id="progress-${esc(ix.field)}"></td>
          <td>
            <button class="btn btn-xs btn-danger"
                    onclick="confirmDropIndex('${esc(s.namespace)}','${esc(ix.field)}')">
              Drop
            </button>
          </td>
        </tr>`).join('')
    : '<tr><td colspan="6" class="text-muted" style="padding:12px">No indices defined</td></tr>';

  const attrRows = attrs.length
    ? attrs.map(a => `
        <tr>
          <td class="text-mono">${esc(a.name)}</td>
          <td>${fieldTypeBadge(a.attr_type, a.list)}</td>
          <td>${a.description ? esc(a.description) : '<span class="text-muted">—</span>'}</td>
          <td style="text-align:center">
            ${embedFields.has(a.name) ? '<span class="badge badge-indexed">✓ Embed</span>' : ''}
          </td>
          <td>
            <div class="gap-8">
              <button class="btn btn-xs btn-ghost"
                      onclick="showEditAttributeModal('${esc(s.namespace)}','${esc(a.name)}')">
                Edit
              </button>
              <button class="btn btn-xs btn-danger"
                      onclick="confirmRemoveAttribute('${esc(s.namespace)}','${esc(a.name)}')">
                Remove
              </button>
            </div>
          </td>
        </tr>`).join('')
    : '<tr><td colspan="5" class="text-muted" style="padding:12px">No attributes defined</td></tr>';

  el.innerHTML = `
    <div class="store-header">
      <span class="store-ns">${esc(s.namespace)}</span>
      ${storeStateBadge(s)}
      ${keyTypeBadge(s.key_type)}
      ${s.semantic_search_enabled
          ? '<span class="badge badge-indexed">✨ Semantic ON</span>'
          : '<span class="badge badge-attr">✨ Semantic OFF</span>'}
      <div style="margin-left:auto;display:flex;gap:8px">
        <button class="btn btn-ghost btn-sm"
                onclick="adminExportSchema('${esc(s.namespace)}')">⬇ Export Schema</button>
        ${deleteStoreButton(s)}
      </div>
    </div>

    <div class="section">
      <div class="section-header">
        <span class="section-title">INDICES (${indices.length} / ${MAX_INDICES})</span>
        <button class="btn btn-sm btn-accent"
                ${indices.length >= MAX_INDICES ? `disabled title="Max ${MAX_INDICES} indices"` : ''}
                onclick="showAddIndexModal('${esc(s.namespace)}')">+ Add Index</button>
      </div>
      <div class="tbl-wrap">
        <table class="tbl">
          <thead><tr>
            <th>Field</th><th>Type</th><th>Description</th><th>Status</th><th style="width:200px">Progress</th><th></th>
          </tr></thead>
          <tbody>${indiceRows}</tbody>
        </table>
      </div>
    </div>

    <div class="section">
      <div class="section-header">
        <span class="section-title">ATTRIBUTES</span>
        <button class="btn btn-sm btn-accent"
                ${s.semantic_search_enabled ? 'disabled title="A vector index already exists — drop it before adding a new one"' : ''}
                onclick="showAddAttributeModal('${esc(s.namespace)}')">+ Add Vector Index</button>
      </div>
      <div class="tbl-wrap">
        <table class="tbl">
          <thead><tr><th>Name</th><th>Type</th><th>Description</th><th>Embed</th><th></th></tr></thead>
          <tbody>${attrRows}</tbody>
        </table>
      </div>
    </div>
    ${renderVectorSettingsSection(s)}`;
  // A build running now (started here, by another client or before a reload)
  // shows its progress in the Progress column.
  if (s.state === 'index_maintenance') resumeBuildPolls(s.namespace);
}

function renderKvSchemaTab(el, s) {
  el.innerHTML = `
    <div class="store-header">
      <span class="store-ns">${esc(s.namespace)}</span>
      <span class="badge badge-kv">KV</span>
      ${storeStateBadge(s)}
      ${keyTypeBadge(s.key_type)}
      ${kvValueTypeBadge(s.value_type)}
      ${s.semantic_search_enabled
          ? '<span class="badge badge-indexed">✨ Semantic ON</span>'
          : '<span class="badge badge-attr">✨ Semantic OFF</span>'}
      <div style="margin-left:auto;display:flex;gap:8px">
        <button class="btn btn-ghost btn-sm"
                onclick="adminExportKvSchema('${esc(s.namespace)}')">⬇ Export Schema</button>
        ${deleteStoreButton(s)}
      </div>
    </div>

    <div class="section">
      <div class="section-header">
        <span class="section-title">KV STORE SCHEMA</span>
      </div>
      <div class="admin-grid" style="margin-top:0">
        <div class="admin-card">
          <div class="admin-card-title">CONFIGURATION</div>
          <div class="stat-row"><span class="stat-key">Namespace</span>
            <span class="stat-val text-mono">${esc(s.namespace)}</span></div>
          <div class="stat-row"><span class="stat-key">Key Type</span>
            <span class="stat-val">${keyTypeBadge(s.key_type)}</span></div>
          <div class="stat-row"><span class="stat-key">Value Type</span>
            <span class="stat-val">${kvValueTypeBadge(s.value_type)}</span></div>
          <div class="stat-row"><span class="stat-key">Semantic Search</span>
            <span class="stat-val">${s.semantic_search_enabled
              ? '<span class="badge badge-indexed">Enabled</span>'
              : '<span class="badge badge-attr">Disabled</span>'}</span></div>
          ${s.ns_id != null
            ? `<div class="stat-row"><span class="stat-key">NS ID</span>
               <span class="stat-val">#${s.ns_id}</span></div>` : ''}
        </div>
        <div class="admin-card">
          <div class="admin-card-title">RESTRICTIONS</div>
          <p class="text-muted" style="line-height:1.6">
            KV stores have typed keys (<strong>str</strong> or <strong>int</strong>) and
            typed values (<strong>int</strong>, <strong>str</strong>, <strong>f32</strong>,
            or <strong>vec_f32</strong>).<br><br>
            Field indices and attributes are not supported. Use the <em>KV</em> tab to
            get, set, and delete individual entries.
            ${s.semantic_search_enabled
              ? '<br><br>Semantic search is enabled — use the <em>Query</em> tab to search by text.'
              : ''}
          </p>
        </div>
      </div>
    </div>
    ${renderVectorSettingsSection(s)}`;
}

// ── Index progress polling ─────────────────────────────────────────────────────
function startProgressPoll(ns, field) {
  const key = `${ns}::${field}`;
  if (state.progressPolls[key]) return;

  const tick = async () => {
    try {
      const progress = await Api.indicesProgressNs(ns);
      const cell = document.getElementById(`progress-${field}`);
      if (!cell) { stopProgressPoll(ns, field); return; }

      const build = (progress?.attribute_builds ?? []).find(b =>
        b.id?.kind === 'field' && b.id?.namespace === ns && b.id?.field === field
      );

      if (!build) {
        cell.innerHTML = '<span class="badge badge-indexed">✓ Built</span>';
        stopProgressPoll(ns, field);
        return;
      }

      const status = (build.status ?? '').toLowerCase();
      if (status === 'running' && !(build.total > 0)) {
        // The build counts the stored documents before it indexes any.
        cell.innerHTML = '<div class="progress-label">counting documents…</div>';
      } else if (status === 'running') {
        const pct = build.indexed / build.total * 100;
        cell.innerHTML = `
          <div class="progress-wrap"><div class="progress-bar" style="width:${pct.toFixed(1)}%"></div></div>
          <div class="progress-label">${pct.toFixed(1)}% (${fmt(build.indexed)} / ${fmt(build.total)})</div>`;
      } else if (status === 'complete') {
        cell.innerHTML = '<span class="badge badge-indexed">✓ Built</span>';
        stopProgressPoll(ns, field);
      } else {
        cell.innerHTML = `<span class="badge badge-error">${esc(build.status)}</span>`;
        stopProgressPoll(ns, field);
      }
    } catch { stopProgressPoll(ns, field); }
  };
  // Show the progress at once, then every second: the schema tab is redrawn
  // while a job runs, and each redraw starts with an empty Progress cell.
  state.progressPolls[key] = setInterval(tick, 1000);
  tick();
}

function stopProgressPoll(ns, field) {
  const key = `${ns}::${field}`;
  clearInterval(state.progressPolls[key]);
  delete state.progressPolls[key];
}

// ── Cursor-based scan pagination ──────────────────────────────────────────────
function _getScanState(id) {
  if (!state.scanCursors[id]) state.scanCursors[id] = { stack: [null], idx: 0 };
  return state.scanCursors[id];
}
function resetScanCursors(id)  { state.scanCursors[id] = { stack: [null], idx: 0 }; }
function currentScanCursor(id) { const s = _getScanState(id); return s.stack[s.idx] ?? null; }
function isScanFirstPage(id)   { return _getScanState(id).idx === 0; }
function getScanPageNum(id)    { return _getScanState(id).idx + 1; }
function advanceScan(id, nextCursor) {
  const s = _getScanState(id);
  s.stack = s.stack.slice(0, s.idx + 1);
  s.stack.push(nextCursor);
  s.idx++;
}
function retreatScan(id) { const s = _getScanState(id); if (s.idx > 0) s.idx--; }
function runScanById(id) {
  const fns = { docRange: doRangeScan, docQueryRange: doQueryRangeScan,
                docPrefix: doPrefixScan, kvRange: doKvRangeScan, kvPrefix: doKvPrefixScan };
  fns[id]?.();
}
function freshScan(id) { resetScanCursors(id); runScanById(id); }
function scanNext(id)  { advanceScan(id, state._nextCursors?.[id]); runScanById(id); }
function scanPrev(id)  { retreatScan(id); runScanById(id); }

// ── Create store modal ────────────────────────────────────────────────────────
function showCreateStoreModal() {
  state.fieldRowSeq = 0;
  openModal(`
    <div class="modal-title">Create New Store</div>

    <div class="modal-section">
      <div class="form-group" style="margin-bottom:16px">
        <label>STORE TYPE</label>
        <div class="radio-group">
          <label><input type="radio" name="cs-type" value="doc" checked
                        onchange="onCreateStoreTypeChange()"> Doc Store</label>
          <label><input type="radio" name="cs-type" value="kv"
                        onchange="onCreateStoreTypeChange()"> KV Store</label>
        </div>
      </div>
      <div class="form-group" style="margin-bottom:16px">
        <label>NAMESPACE</label>
        <input type="text" id="cs-ns" placeholder="e.g. users, orders, products"
               style="max-width:320px" />
      </div>

      <!-- Doc Store key types -->
      <div id="cs-doc-key" class="form-group">
        <label>KEY TYPE</label>
        <div class="radio-group">
          <label><input type="radio" name="cs-kt" value="uuid" checked
                        onchange="onDocKeyTypeChange()"> uuid</label>
          <label><input type="radio" name="cs-kt" value="u64"
                        onchange="onDocKeyTypeChange()"> u64</label>
          <label><input type="radio" name="cs-kt" value="u128"
                        onchange="onDocKeyTypeChange()"> u128</label>
          <label><input type="radio" name="cs-kt" value="str"
                        onchange="onDocKeyTypeChange()"> str</label>
        </div>
        <div id="cs-doc-key-note" class="text-muted" style="margin-top:6px;display:none">
          UTF-8, 1–${MAX_STR_KEY_LEN} bytes, ordered lexicographically — so range and
          prefix scans read in string order. Vary the <strong>leading</strong> bytes:
          keys sharing their first 8 bytes (e.g. <code style="font-family:monospace">user:profile:…</code>)
          all land in one storage bucket.
        </div>
      </div>

      <!-- KV Store fields (hidden by default) -->
      <div id="cs-kv-fields" style="display:none">
        <div class="form-group" style="margin-bottom:12px">
          <label>KEY TYPE</label>
          <div class="radio-group">
            <label><input type="radio" name="cs-kv-kt" value="str" checked> str</label>
            <label><input type="radio" name="cs-kv-kt" value="int"> int</label>
          </div>
          <div class="text-muted" style="margin-top:6px">
            str keys are UTF-8 and capped at ${MAX_STR_KEY_LEN} bytes.
          </div>
        </div>
        <div class="form-group" style="margin-bottom:12px">
          <label>VALUE TYPE</label>
          <div class="radio-group">
            <label><input type="radio" name="cs-kv-vt" value="str" checked
                          onchange="onKvValueTypeChange()"> str</label>
            <label><input type="radio" name="cs-kv-vt" value="int"
                          onchange="onKvValueTypeChange()"> int</label>
            <label><input type="radio" name="cs-kv-vt" value="f32"
                          onchange="onKvValueTypeChange()"> f32</label>
            <label><input type="radio" name="cs-kv-vt" value="vec_f32"
                          onchange="onKvValueTypeChange()"> vec_f32</label>
          </div>
        </div>
        <div id="cs-kv-semantic-row" class="form-group">
          <label class="radio-group" style="gap:8px">
            <input type="checkbox" id="cs-kv-semantic" onchange="syncVectorSpecForms()" />
            Enable semantic search <span class="text-muted">(str value type only)</span>
          </label>
          <div id="cs-kv-vset-wrap" style="display:none;margin-top:10px">${renderVectorSpecForm('cs-kv')}</div>
        </div>
      </div>
    </div>

    <!-- Doc Store: fields builder (hidden for KV) -->
    <div id="cs-doc-fields-section" class="modal-section">
      <div class="modal-section-title">FIELDS
        <span class="text-muted" style="font-weight:400;margin-left:8px">
          — toggle "Indexed" to control whether a field becomes an index or attribute
        </span>
      </div>
      <div class="field-builder-header">
        <span>Field Name</span><span>Type</span><span style="text-align:center" title="${LIST_FIELD_TIP}">List</span><span style="text-align:center">Indexed</span>
        <span>Description</span><span style="text-align:center" title="Check to include this field in semantic search embedding (str type only, not a list)">Embed</span><span></span>
      </div>
      <div id="cs-fields" class="field-builder"></div>
      <div class="add-field-row">
        <button class="btn btn-sm btn-ghost" onclick="addCreateStoreField()">+ Add Field</button>
      </div>
    </div>

    <!-- Doc Store: semantic search -->
    <div id="cs-doc-semantic-section" class="modal-section">
      <div class="modal-section-title">SEMANTIC SEARCH</div>
      <div class="form-group">
        <label class="radio-group" style="gap:8px">
          <input type="checkbox" id="cs-semantic-enabled" onchange="onSemanticEnabledChange()" />
          Enable semantic search — check one or more <strong>Embed</strong> fields above (str type only)
        </label>
      </div>
      <div id="cs-doc-vset-wrap" style="display:none;margin-top:10px">${renderVectorSpecForm('cs-doc')}</div>
    </div>

    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-accent" onclick="submitCreateStore()">Create Store</button>
    </div>
  `);
  addCreateStoreField();
  fillVectorSpecForm('cs-doc');
  fillVectorSpecForm('cs-kv');
}

/** Show the vector-index settings only while semantic search is ticked. */
function syncVectorSpecForms() {
  const show = (wrap, cb) => {
    const w = document.getElementById(wrap);
    if (w) w.style.display = document.getElementById(cb)?.checked ? '' : 'none';
  };
  show('cs-doc-vset-wrap', 'cs-semantic-enabled');
  show('cs-kv-vset-wrap', 'cs-kv-semantic');
}

function onCreateStoreTypeChange() {
  const isKv = document.querySelector('input[name="cs-type"]:checked')?.value === 'kv';
  document.getElementById('cs-doc-key').style.display          = isKv ? 'none' : '';
  document.getElementById('cs-kv-fields').style.display        = isKv ? '' : 'none';
  document.getElementById('cs-doc-fields-section').style.display = isKv ? 'none' : '';
  document.getElementById('cs-doc-semantic-section').style.display = isKv ? 'none' : '';
}

function onDocKeyTypeChange() {
  const kt   = document.querySelector('input[name="cs-kt"]:checked')?.value;
  const note = document.getElementById('cs-doc-key-note');
  if (note) note.style.display = kt === 'str' ? '' : 'none';
}

function onKvValueTypeChange() {
  const vt = document.querySelector('input[name="cs-kv-vt"]:checked')?.value;
  const semRow = document.getElementById('cs-kv-semantic-row');
  const semCb  = document.getElementById('cs-kv-semantic');
  if (vt !== 'str') {
    semRow.style.opacity = '0.4';
    if (semCb) { semCb.checked = false; semCb.disabled = true; }
    syncVectorSpecForms();
  } else {
    semRow.style.opacity = '';
    if (semCb) semCb.disabled = false;
  }
}

function addCreateStoreField() {
  const idx = state.fieldRowSeq++;
  const row = document.createElement('div');
  row.className = 'field-row';
  row.id = `cs-field-${idx}`;
  row.innerHTML = `
    <input type="text" class="field-name" placeholder="field_name" />
    <select class="field-type" onchange="syncFieldRow(${idx})">
      <option value="str">str</option>
      <option value="int">int</option>
      <option value="bool">bool</option>
    </select>
    <label class="indexed-toggle" title="${LIST_FIELD_TIP}">
      <input type="checkbox" class="field-list" onchange="syncFieldRow(${idx})" />
    </label>
    <label class="indexed-toggle">
      <input type="checkbox" class="field-indexed" onchange="syncFieldRow(${idx})" />
      Indexed
    </label>
    <input type="text" class="field-desc" placeholder="description (optional)" />
    <label class="embed-toggle" style="text-align:center" title="Include this str field in semantic search embedding">
      <input type="checkbox" class="field-semantic"
             onchange="onEmbedFieldToggle()" />
    </label>
    <button class="field-remove-btn" onclick="removeCreateStoreField(${idx})" title="Remove">✕</button>
  `;
  document.getElementById('cs-fields').appendChild(row);
}

/** Only a single-value str field that is not indexed can be embedded. */
function syncFieldRow(idx) {
  const row     = document.getElementById(`cs-field-${idx}`);
  const embedCb = row.querySelector('.field-semantic');
  const embeddable = row.querySelector('.field-type').value === 'str'
    && !row.querySelector('.field-list').checked
    && !row.querySelector('.field-indexed').checked;
  if (!embeddable && embedCb.checked) {
    embedCb.checked = false;
    syncSemanticEnabled();
  }
  embedCb.disabled = !embeddable;
}

function removeCreateStoreField(idx) {
  const row = document.getElementById(`cs-field-${idx}`);
  const wasEmbed = row?.querySelector('.field-semantic')?.checked;
  row?.remove();
  if (wasEmbed) syncSemanticEnabled();
}

function onEmbedFieldToggle() {
  // Auto-enable/disable the semantic search checkbox based on current selections
  syncSemanticEnabled();
}

function syncSemanticEnabled() {
  const anyChecked = document.querySelectorAll('#cs-fields .field-semantic:checked').length > 0;
  document.getElementById('cs-semantic-enabled').checked = anyChecked;
  syncVectorSpecForms();
}

function onSemanticEnabledChange() {
  // If the user manually unchecks, clear all embed checkbox selections
  if (!document.getElementById('cs-semantic-enabled').checked) {
    document.querySelectorAll('#cs-fields .field-semantic').forEach(cb => { cb.checked = false; });
  }
  syncVectorSpecForms();
}

async function submitCreateStore() {
  const ns       = document.getElementById('cs-ns').value.trim();
  if (!ns) { toast('Namespace is required', 'error'); return; }
  const storeType = document.querySelector('input[name="cs-type"]:checked')?.value ?? 'doc';

  const btn = document.querySelector('#modal-content .btn-accent');
  btn.disabled = true; btn.textContent = 'Creating…';

  if (storeType === 'kv') {
    const keyType   = document.querySelector('input[name="cs-kv-kt"]:checked')?.value ?? 'str';
    const valueType = document.querySelector('input[name="cs-kv-vt"]:checked')?.value ?? 'str';
    const semantic  = document.getElementById('cs-kv-semantic')?.checked ?? false;
    if (semantic && valueType !== 'str') {
      toast('Semantic search requires value_type = str', 'error');
      btn.disabled = false; btn.textContent = 'Create Store'; return;
    }
    const payload = { namespace: ns, store_type: 'kv', key_type: keyType, value_type: valueType };
    try {
      if (semantic) {
        payload.semantic_search_enabled = true;
        payload.vector_index = collectVectorSpec('cs-kv');
      }
      await Api.createStore(payload);
      closeModal();
      toast(`KV store '${ns}' is being created…`);
      await loadStores();
      selectStore(ns, 'kv');
      switchTab('schema');
      const reached = await waitForStoreState(ns, ['created', 'index_maintenance', 'gone']);
      const created = reached === 'created' || reached === 'index_maintenance';
      toast(created ? `KV store '${ns}' created` : `KV store '${ns}' was not created (see Admin → Lifecycle)`, created ? 'success' : 'error');
      await loadStores();
    } catch (e) {
      toast(e.message, 'error');
      btn.disabled = false; btn.textContent = 'Create Store';
    }
    return;
  }

  // Doc store path
  const keyType = document.querySelector('input[name="cs-kt"]:checked')?.value ?? 'uuid';
  const rows    = document.querySelectorAll('#cs-fields .field-row');
  const indices = [], attributes = [];

  rows.forEach(row => {
    const name    = row.querySelector('.field-name').value.trim();
    const type    = row.querySelector('.field-type').value;
    const list    = row.querySelector('.field-list').checked;
    const indexed = row.querySelector('.field-indexed').checked;
    const desc    = row.querySelector('.field-desc').value.trim();
    if (!name) return;
    const spec = indexed ? { field: name, index_type: type } : { name, attr_type: type };
    if (list) spec.list = true;
    if (desc) spec.description = desc;
    (indexed ? indices : attributes).push(spec);
  });

  if (indices.length > MAX_INDICES) {
    toast(`Max ${MAX_INDICES} indexed fields allowed`, 'error');
    btn.disabled = false; btn.textContent = 'Create Store'; return;
  }

  const semanticEnabled = document.getElementById('cs-semantic-enabled')?.checked ?? false;
  const embeddingFields = Array.from(
    document.querySelectorAll('#cs-fields .field-semantic:checked')
  ).map(cb => cb.closest('.field-row').querySelector('.field-name').value.trim())
   .filter(Boolean);

  if (semanticEnabled && embeddingFields.length === 0) {
    toast('Check at least one Embed field (str type) for semantic search', 'error');
    btn.disabled = false; btn.textContent = 'Create Store'; return;
  }

  const payload = { namespace: ns, store_type: 'doc', key_type: keyType, indices, attributes };
  try {
    if (semanticEnabled) {
      payload.semantic_search_enabled = true;
      payload.embedding_fields = embeddingFields;
      payload.vector_index = collectVectorSpec('cs-doc');
    }
    await Api.createStore(payload);
    closeModal();
    toast(`Store '${ns}' is being created…`);
    await loadStores();
    selectStore(ns, 'doc');
    switchTab('schema');
    const reached = await waitForStoreState(ns, ['created', 'index_maintenance', 'gone']);
    const created = reached === 'created' || reached === 'index_maintenance';
    toast(created ? `Store '${ns}' created` : `Store '${ns}' was not created (see Admin → Lifecycle)`, created ? 'success' : 'error');
    await loadStores();
  } catch (e) {
    toast(e.message, 'error');
    btn.disabled = false; btn.textContent = 'Create Store';
  }
}

// ── Delete store ──────────────────────────────────────────────────────────────
/** The Delete Store button: refused by the server while the store is not
 *  `created` (an index job runs, or it is being created or dropped), except
 *  for a store whose setup the server gave up on (`parked` while `creating`). */
function deleteStoreButton(s) {
  const droppable = !s.state || s.state === 'created' || (s.state === 'creating' && s.parked);
  const busy = !droppable;
  const why = s.state === 'index_maintenance'
    ? 'An index job is running: wait for it, or cancel it in Admin → Lifecycle, then drop the store.'
    : `The store is ${s.state}.`;
  return `<button class="btn btn-danger btn-sm" ${busy ? `disabled title="${esc(why)}"` : ''}
                onclick="confirmDeleteStore('${esc(s.namespace)}')">🗑 Delete Store</button>`;
}

function confirmDeleteStore(ns) {
  const typeLabel = isKvStore() ? 'KV store' : 'store';
  const detail    = isKvStore()
    ? 'all its entries and schema'
    : 'all its documents, indices, and schema';
  openModal(`
    <div class="modal-title">Delete ${typeLabel.charAt(0).toUpperCase() + typeLabel.slice(1)}</div>
    <p class="confirm-msg">
      Permanently delete <span class="confirm-ns">${esc(ns)}</span> and ${detail}?
      This cannot be undone.
    </p>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="doDeleteStore('${esc(ns)}')">Delete</button>
    </div>
  `);
}

async function doDeleteStore(ns) {
  try {
    // DELETE /stores/{ns} resolves the kind from the stored schema.
    await Api.deleteStore(ns);
    closeModal();
    toast(`Store '${ns}' is being deleted…`);
    if (state.selectedStore?.namespace === ns) {
      state.selectedStore = null;
      state.selectedStoreType = null;
      updateTabLabels();
    }
    await loadStores();
    renderSchemaTab();
    const reached = await waitForStoreState(ns, ['gone']);
    const gone = reached === 'gone';
    toast(gone ? `Store '${ns}' deleted` : reached === 'parked' ? `Store '${ns}' could not be deleted (see Admin → Lifecycle)` : `Store '${ns}' is still being deleted (see Admin → Lifecycle)`, gone ? 'success' : 'error');
    await loadStores();
  } catch (e) { toast(e.message, 'error'); }
}

// ── Add index modal ───────────────────────────────────────────────────────────
function showAddIndexModal(ns) {
  openModal(`
    <div class="modal-title">Add Index — ${esc(ns)}</div>
    <div class="modal-section">
      <div class="form-group" style="margin-bottom:14px">
        <label>FIELD NAME</label>
        <input type="text" id="ai-field" placeholder="e.g. status" style="max-width:280px"
               oninput="prefillAddIndex()" />
      </div>
      <div class="form-group" style="margin-bottom:14px">
        <label>INDEX TYPE</label>
        <select id="ai-type" style="max-width:160px">
          <option value="str">str</option>
          <option value="int">int</option>
          <option value="bool">bool</option>
        </select>
      </div>
      <div class="form-group" style="margin-bottom:14px">
        <label class="radio-group" style="gap:8px">
          <input type="checkbox" id="ai-list" />
          List <span class="text-muted">— the field holds an array of up to ${MAX_LIST_VALUES} values, queried with CONTAINS</span>
        </label>
      </div>
      <div class="form-group">
        <label>DESCRIPTION <span class="text-muted">(optional)</span></label>
        <input type="text" id="ai-desc" placeholder="short description" />
      </div>
      <p class="text-muted" style="margin-top:10px">
        A <code>field_build</code> job activates the index moments after you add it, so new
        writes are indexed from then on, and indexes the documents already stored in the
        background (Admin → Lifecycle shows it, and can cancel it).
      </p>
    </div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-accent" onclick="submitAddIndex('${esc(ns)}')">Add Index</button>
    </div>
  `);
}

/** A field already declared as an attribute starts with its declared type, so
 *  that a list attribute is not indexed as a single-value field by accident. */
function prefillAddIndex() {
  const name = document.getElementById('ai-field').value.trim();
  const attr = (state.selectedStore?.attributes ?? []).find(a => a.name === name);
  if (!attr) return;
  document.getElementById('ai-type').value   = attr.attr_type;
  document.getElementById('ai-list').checked = !!attr.list;
  document.getElementById('ai-desc').value   = attr.description ?? '';
}

async function submitAddIndex(ns) {
  const field = document.getElementById('ai-field').value.trim();
  const type  = document.getElementById('ai-type').value;
  const desc  = document.getElementById('ai-desc').value.trim();
  const spec  = { field, index_type: type };
  if (document.getElementById('ai-list').checked) spec.list = true;
  if (desc) spec.description = desc;
  if (!field) { toast('Field name is required', 'error'); return; }

  try {
    const r = await Api.addIndex(ns, spec);
    closeModal();
    toast(`Index on '${field}' added — job ${r?.job ?? 'field_build'} is building it`);
    await loadStores();
    renderSchemaTab();
    // The job lists the index once it has activated it; following the job
    // shows the new row, and its build's progress, as soon as it is listed.
    afterJobStarted(ns);
  } catch (e) { toast(e.message, 'error'); }
}

// ── Drop index ────────────────────────────────────────────────────────────────
function confirmDropIndex(ns, field) {
  openModal(`
    <div class="modal-title">Drop Index</div>
    <p class="confirm-msg">
      Drop the index on <span class="confirm-ns">${esc(field)}</span> in
      <strong>${esc(ns)}</strong>?
      The field data is kept; the field becomes a plain attribute.
    </p>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="doDropIndex('${esc(ns)}','${esc(field)}')">Drop Index</button>
    </div>
  `);
}

async function doDropIndex(ns, field) {
  try {
    await Api.dropIndex(ns, field);
    stopProgressPoll(ns, field);
    closeModal();
    toast(`Dropping the index on '${field}'…`);
    await afterJobStarted(ns);
    toast(`Index on '${field}' dropped`);
    renderSchemaTab();
  } catch (e) { toast(e.message, 'error'); }
}

// ── Add vector index attribute ────────────────────────────────────────────────
function showAddAttributeModal(ns) {
  openModal(`
    <div class="modal-title">Add Vector Index — ${esc(ns)}</div>
    <div class="modal-section">
      <div class="modal-section-title">EMBEDDING FIELDS</div>
      <p class="text-muted" style="margin:0 0 12px">
        Each name feeds the namespace's single vector index: an existing <strong>str</strong>
        attribute (such as a field of a dropped vector index) is used as it is, and any other
        name is declared as a new <strong>str</strong> attribute. The text of all listed fields is embedded together for
        semantic search. To change the field set later, drop the vector index and add it again.
      </p>
      <div id="vec-fields" class="field-builder"></div>
      <div class="add-field-row">
        <button class="btn btn-sm btn-ghost" onclick="addVectorIndexField()">+ Add Field</button>
      </div>
    </div>
    <div class="modal-section">
      <div class="modal-section-title">VECTOR INDEX SETTINGS</div>
      ${renderVectorSpecForm('vec-add')}
    </div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-accent" onclick="submitAddVectorIndex('${esc(ns)}')">Create Vector Index</button>
    </div>
  `);
  addVectorIndexField();
  fillVectorSpecForm('vec-add');
}

function addVectorIndexField() {
  const row = document.createElement('div');
  row.className = 'vec-field-row';
  row.innerHTML = `
    <input type="text" class="vec-field-input" placeholder="e.g. description" />
    <button class="field-remove-btn" onclick="this.closest('.vec-field-row').remove()" title="Remove">✕</button>
  `;
  document.getElementById('vec-fields').appendChild(row);
}

function showEditAttributeModal(ns, name) {
  const s    = state.selectedStore;
  const attr = (s?.attributes ?? []).find(a => a.name === name);
  if (!attr) return;
  const type = attr.attr_type;
  const desc = attr.description ?? '';
  const embedded = (s.embedding_fields ?? []).includes(name);
  openModal(`
    <div class="modal-title">Edit Attribute — ${esc(name)}</div>
    <div class="modal-section">
      <div class="form-group" style="margin-bottom:14px">
        <label>NAME</label>
        <input type="text" value="${esc(name)}" disabled style="max-width:280px;opacity:.6" />
      </div>
      <div class="form-group" style="margin-bottom:14px">
        <label>TYPE</label>
        <select id="attr-type" style="max-width:160px">
          <option value="str"  ${type==='str'  ?'selected':''}>str</option>
          <option value="int"  ${type==='int'  ?'selected':''}>int</option>
          <option value="bool" ${type==='bool' ?'selected':''}>bool</option>
        </select>
      </div>
      <div class="form-group" style="margin-bottom:14px">
        <label class="radio-group" style="gap:8px">
          <input type="checkbox" id="attr-list" ${attr.list ? 'checked' : ''} ${embedded ? 'disabled' : ''} />
          List <span class="text-muted">— ${embedded ? 'an embedded field cannot be a list' : 'the field holds an array of this type'}</span>
        </label>
      </div>
      <div class="form-group">
        <label>DESCRIPTION <span class="text-muted">(optional)</span></label>
        <input type="text" id="attr-desc" value="${esc(desc)}" placeholder="short description" />
      </div>
    </div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-accent"
              onclick="submitUpdateAttribute('${esc(ns)}','${esc(name)}')">Save</button>
    </div>
  `);
}

async function submitAddVectorIndex(ns) {
  const fields = [...document.querySelectorAll('#vec-fields .vec-field-input')]
    .map(i => i.value.trim())
    .filter(Boolean);
  if (fields.length === 0) { toast('At least one field is required', 'error'); return; }
  if (new Set(fields).size !== fields.length) { toast('Duplicate field names', 'error'); return; }
  try {
    await Api.amendSchema(ns, { op: 'enable_vector_index', fields, vector_index: collectVectorSpec('vec-add') });
    closeModal();
    toast(`Vector index created over ${fields.length} field${fields.length !== 1 ? 's' : ''}`);
    await loadStores(); renderSchemaTab();
  } catch (e) { toast(e.message, 'error'); }
}

async function submitUpdateAttribute(ns, name) {
  const type = document.getElementById('attr-type').value;
  const desc = document.getElementById('attr-desc').value.trim();
  // The server sets `list` to what the request says, and to false when it says
  // nothing: always send it, or an edit would turn a list field into a single value.
  const list = document.getElementById('attr-list').checked;
  const op = { op: 'update_attribute', name, attr_type: type, list };
  if (desc) op.description = desc;
  try {
    await Api.amendSchema(ns, op);
    closeModal(); toast(`Attribute '${name}' updated`);
    await loadStores(); renderSchemaTab();
  } catch (e) { toast(e.message, 'error'); }
}

function confirmRemoveAttribute(ns, name) {
  openModal(`
    <div class="modal-title">Remove Attribute</div>
    <p class="confirm-msg">
      Remove attribute <span class="confirm-ns">${esc(name)}</span> from the schema of
      <strong>${esc(ns)}</strong>?
      Existing document data is unaffected.
    </p>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger"
              onclick="doRemoveAttribute('${esc(ns)}','${esc(name)}')">Remove</button>
    </div>
  `);
}

async function doRemoveAttribute(ns, name) {
  try {
    const r = await Api.amendSchema(ns, { op: 'remove_attribute', name });
    closeModal();
    if (r?.job) {
      // The last embedding field: semantic search is off, and a vector_cleanup
      // job removes the vector index in the background.
      toast(`Attribute '${name}' removed; semantic search is off and its vector index is being removed…`);
      await loadStores(); renderSchemaTab();
      await afterJobStarted(ns);
      toast(`Vector index of '${ns}' removed`);
    } else {
      toast(`Attribute '${name}' removed`);
    }
    await loadStores(); renderSchemaTab();
  } catch (e) { toast(e.message, 'error'); }
}

// ── Documents / KV tab ────────────────────────────────────────────────────────
function renderDocumentsTab() {
  const el = document.getElementById('tab-documents');
  const rangeLimit = parseInt(document.getElementById('range-limit')?.value) || 20;
  const s  = state.selectedStore;
  if (!s) {
    el.innerHTML = `<div class="welcome"><p class="welcome-icon">📄</p>
      <p>Select a store first to browse and edit entries.</p></div>`;
    return;
  }

  if (isKvStore()) { renderKvTab(el, s); return; }

  const sub = state.docSubTab;
  el.innerHTML = `
    <div class="sub-tab-nav">
      ${['get','put','delete','range'].map(t => `
        <button class="sub-tab-btn ${sub===t?'active':''}"
                onclick="switchDocSubTab('${t}')">${t === 'range' ? 'Range Scan' : t.charAt(0).toUpperCase()+t.slice(1)}</button>
      `).join('')}
    </div>

    <!-- GET -->
    <div id="doc-get" class="sub-panel ${sub==='get'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>DOCUMENT ID</label>
          <input type="text" id="get-id" placeholder="${docIdPlaceholder(s)}" />
        </div>
        <button class="btn btn-accent" onclick="doGetDoc()">Fetch</button>
      </div>
      <div id="get-result"></div>
    </div>

    <!-- PUT -->
    <div id="doc-put" class="sub-panel ${sub==='put'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>DOCUMENT ID</label>
          <input type="text" id="put-id" placeholder="${docIdPlaceholder(s, true)}" />
        </div>
        <button class="btn btn-accent" onclick="doPutDoc()">Upsert</button>
      </div>
      <div class="form-group" style="margin-bottom:10px">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
          <label>JSON BODY</label>
          <button class="btn btn-sm btn-secondary" onclick="triggerJsonFilePicker()">📁 Browse JSON File</button>
        </div>
        <textarea id="put-body" rows="10" placeholder='{"name": "Alice", "status": "active", "age": 30}'></textarea>
      </div>
      <div id="put-result"></div>
    </div>

    <!-- DELETE -->
    <div id="doc-delete" class="sub-panel ${sub==='delete'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>DOCUMENT ID</label>
          <input type="text" id="del-id" placeholder="${docIdPlaceholder(s, true)}" />
        </div>
        <button class="btn btn-danger" onclick="confirmDeleteDoc()">Delete</button>
      </div>
      <div id="del-result"></div>
    </div>

    <!-- RANGE SCAN -->
    <div id="doc-range" class="sub-panel ${sub==='range'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>START KEY <span class="text-muted">(inclusive)</span></label>
          <input type="text" id="range-start" placeholder="${docRangeStartPlaceholder(s)}" />
        </div>
        <div class="form-group" style="flex:1">
          <label>END KEY <span class="text-muted">(exclusive, optional)</span></label>
          <input type="text" id="range-end" placeholder="leave blank for open scan" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>LIMIT</label>
          <input type="number" id="range-limit" value="${rangeLimit}" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="freshScan('docRange')">Scan</button>
      </div>
      <div id="range-result"></div>
    </div>
  `;
}

function renderKvTab(el, s) {
  const sub = state.docSubTab === 'put' ? 'set' : state.docSubTab;
  const validSubs = ['get', 'set', 'delete'];
  const activeSub = validSubs.includes(sub) ? sub : 'get';

  const keyPlaceholder = s.key_type === 'int' ? 'e.g. 42' : 'e.g. session:abc123';

  const valueInput = (() => {
    switch (s.value_type) {
      case 'int':
        return `<input type="number" id="kv-value" placeholder="e.g. 42" style="max-width:240px" />`;
      case 'f32':
        return `<input type="number" id="kv-value" placeholder="e.g. 3.14" step="any" style="max-width:240px" />`;
      case 'vec_f32':
        return `<textarea id="kv-value" rows="4" placeholder="[0.1, 0.2, 0.3, ...]"></textarea>`;
      default: // str
        return `<input type="text" id="kv-value" placeholder="e.g. hello world" />`;
    }
  })();

  el.innerHTML = `
    <div class="sub-tab-nav">
      ${['get','set','delete'].map(t => `
        <button class="sub-tab-btn ${activeSub===t?'active':''}"
                onclick="switchKvSubTab('${t}')">${t.charAt(0).toUpperCase()+t.slice(1)}</button>
      `).join('')}
    </div>

    <!-- GET -->
    <div id="kv-get" class="sub-panel ${activeSub==='get'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>KEY</label>
          <input type="${s.key_type === 'int' ? 'number' : 'text'}" id="kv-get-key"
                 placeholder="${keyPlaceholder}" />
        </div>
        <button class="btn btn-accent" onclick="doGetKv()">Fetch</button>
      </div>
      <div id="kv-get-result"></div>
    </div>

    <!-- SET -->
    <div id="kv-set" class="sub-panel ${activeSub==='set'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>KEY</label>
          <input type="${s.key_type === 'int' ? 'number' : 'text'}" id="kv-set-key"
                 placeholder="${keyPlaceholder}" />
        </div>
        <button class="btn btn-accent" onclick="doPutKv()">Set</button>
      </div>
      <div class="form-group" style="margin-bottom:10px">
        <label>VALUE <span class="badge badge-kv" style="margin-left:4px">${esc(s.value_type)}</span></label>
        ${valueInput}
      </div>
      <div id="kv-set-result"></div>
    </div>

    <!-- DELETE -->
    <div id="kv-delete" class="sub-panel ${activeSub==='delete'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>KEY</label>
          <input type="${s.key_type === 'int' ? 'number' : 'text'}" id="kv-del-key"
                 placeholder="${keyPlaceholder}" />
        </div>
        <button class="btn btn-danger" onclick="confirmDeleteKv()">Delete</button>
      </div>
      <div id="kv-del-result"></div>
    </div>
  `;
}

function switchKvSubTab(t) {
  state.docSubTab = t;
  renderDocumentsTab();
}

async function doGetKv() {
  const key = document.getElementById('kv-get-key').value.trim();
  const ns  = state.selectedStore?.namespace;
  const el  = document.getElementById('kv-get-result');
  if (!key || !ns) return;
  const bad = strKeyIssue(state.selectedStore, key);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const value = await Api.getKv(ns, key);
    if (value == null) {
      el.innerHTML = '<div class="alert alert-error">Key not found</div>';
    } else {
      el.innerHTML = `
        <div class="results-header"><span class="result-count">1 result</span></div>
        <div class="tbl-wrap"><table class="tbl">
          <thead><tr><th>Key</th><th>Value</th></tr></thead>
          <tbody><tr>
            <td class="text-mono">${esc(key)}</td>
            <td><div class="json-view" style="max-height:200px;overflow:auto">${prettyJson(value)}</div></td>
          </tr></tbody>
        </table></div>`;
    }
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function doPutKv() {
  const key   = document.getElementById('kv-set-key').value.trim();
  const rawVal = document.getElementById('kv-value').value.trim();
  const ns    = state.selectedStore?.namespace;
  const el    = document.getElementById('kv-set-result');
  if (!key || !ns) return;
  const badKey = strKeyIssue(state.selectedStore, key);
  if (badKey) { el.innerHTML = `<div class="alert alert-error">${esc(badKey)}</div>`; return; }

  let value;
  const vt = state.selectedStore?.value_type;
  try {
    if (vt === 'int') {
      value = parseInt(rawVal, 10);
      if (isNaN(value)) throw new Error('Value must be an integer');
    } else if (vt === 'f32') {
      value = parseFloat(rawVal);
      if (isNaN(value)) throw new Error('Value must be a number');
    } else if (vt === 'vec_f32') {
      value = JSON.parse(rawVal);
      if (!Array.isArray(value)) throw new Error('Value must be a JSON array');
    } else {
      value = rawVal; // str — send as bare string JSON
    }
  } catch (parseErr) {
    el.innerHTML = `<div class="alert alert-error">${esc(parseErr.message)}</div>`;
    return;
  }

  el.innerHTML = '<div class="spinner"></div>';
  try {
    await Api.putKv(ns, key, value);
    el.innerHTML = '<div class="alert alert-success">Value set successfully</div>';
    toast('Value set');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

function confirmDeleteKv() {
  const key = document.getElementById('kv-del-key').value.trim();
  const ns  = state.selectedStore?.namespace;
  if (!key || !ns) { toast('Enter a key', 'error'); return; }
  const bad = strKeyIssue(state.selectedStore, key);
  if (bad) { toast(bad, 'error'); return; }
  openModal(`
    <div class="modal-title">Delete KV Entry</div>
    <p class="confirm-msg">
      Delete key <span class="confirm-ns">${esc(key)}</span>
      from <strong>${esc(ns)}</strong>?
    </p>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="doDeleteKv('${esc(ns)}','${esc(key)}')">Delete</button>
    </div>
  `);
}

async function doDeleteKv(ns, key) {
  try {
    await Api.deleteKv(ns, key);
    closeModal();
    const el = document.getElementById('kv-del-result');
    if (el) el.innerHTML = '<div class="alert alert-success">Key deleted</div>';
    toast('Key deleted');
  } catch (e) { toast(e.message, 'error'); }
}

function switchDocSubTab(t) {
  state.docSubTab = t;
  renderDocumentsTab();
}

async function doGetDoc() {
  const id  = document.getElementById('get-id').value.trim();
  const ns  = state.selectedStore?.namespace;
  const el  = document.getElementById('get-result');
  if (!id || !ns) return;
  const bad = strKeyIssue(state.selectedStore, id);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const doc = await Api.getDoc(ns, id);
    el.innerHTML = doc == null
      ? '<div class="alert alert-error">Document not found</div>'
      : renderDocResults([{ id, doc }]);
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

// File picker bridge for the PUT textarea
function triggerJsonFilePicker() {
  document.getElementById('json-file-input').click();
}

function handleJsonFile(e) {
  const file = e.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    try {
      const parsed = JSON.parse(ev.target.result);
      const ta = document.getElementById('put-body');
      if (ta) {
        ta.value = JSON.stringify(parsed, null, 2);
        toast(`Loaded ${file.name}`);
      }
    } catch (err) {
      toast('Invalid JSON: ' + err.message, 'error');
    }
  };
  reader.readAsText(file);
  e.target.value = ''; // reset so same file can be re-selected
}

async function doPutDoc() {
  const id   = document.getElementById('put-id').value.trim();
  const body = document.getElementById('put-body').value.trim();
  const ns   = state.selectedStore?.namespace;
  const el   = document.getElementById('put-result');
  if (!id || !ns) return;
  const bad = strKeyIssue(state.selectedStore, id);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  let doc;
  try { doc = JSON.parse(body); }
  catch { el.innerHTML = '<div class="alert alert-error">Invalid JSON body</div>'; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    await Api.putDoc(ns, id, doc);
    el.innerHTML = '<div class="alert alert-success">Document upserted successfully</div>';
    toast('Document saved');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

function confirmDeleteDoc() {
  const id = document.getElementById('del-id').value.trim();
  const ns = state.selectedStore?.namespace;
  if (!id || !ns) { toast('Enter a document ID', 'error'); return; }
  const bad = strKeyIssue(state.selectedStore, id);
  if (bad) { toast(bad, 'error'); return; }
  openModal(`
    <div class="modal-title">Delete Document</div>
    <p class="confirm-msg">
      Delete document <span class="confirm-ns">${esc(id)}</span>
      from <strong>${esc(ns)}</strong>?
    </p>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="doDeleteDoc('${esc(ns)}','${esc(id)}')">Delete</button>
    </div>
  `);
}

async function doDeleteDoc(ns, id) {
  try {
    await Api.deleteDoc(ns, id);
    closeModal();
    const el = document.getElementById('del-result');
    if (el) el.innerHTML = '<div class="alert alert-success">Document deleted</div>';
    toast('Document deleted');
  } catch (e) { toast(e.message, 'error'); }
}

async function doRangeScan() {
  const start = document.getElementById('range-start').value.trim();
  const end   = document.getElementById('range-end').value.trim() || undefined;
  const limit = parseInt(document.getElementById('range-limit').value) || 20;
  const ns    = state.selectedStore?.namespace;
  const el    = document.getElementById('range-result');
  if (!start || !ns) { toast('Start key is required', 'error'); return; }
  const bad = strKeyIssue(state.selectedStore, start)
           ?? (end ? strKeyIssue(state.selectedStore, end) : null);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data   = await Api.rangeScan(ns, start, end, currentScanCursor('docRange'), limit);
    el.innerHTML = renderDocResults(data, 'docRange');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

// ── Query tab ─────────────────────────────────────────────────────────────────
function renderQueryTab() {
  const el = document.getElementById('tab-query');
  const qRangeLimit  = parseInt(document.getElementById('q-range-limit')?.value)  || 20;
  const qPrefixLimit = parseInt(document.getElementById('q-prefix-limit')?.value) || 20;
  const s  = state.selectedStore;
  if (!s) {
    el.innerHTML = `<div class="welcome"><p class="welcome-icon">🔍</p>
      <p>Select a store first to run queries.</p></div>`;
    return;
  }

  if (isKvStore()) { renderKvQueryTab(el, s); return; }

  const sub = state.querySubTab;
  const indices = s.indices ?? [];
  const indexHint = indices.length
    ? indices.map(i => `${i.field} (${fieldTypeLabel(i.index_type, i.list)})`).join(', ')
    : 'No indices defined';
  const semanticTab = s.semantic_search_enabled
    ? `<button class="sub-tab-btn ${sub==='semantic'?'active':''}"
               onclick="switchQuerySubTab('semantic')">Semantic Search</button>` : '';

  el.innerHTML = `
    <div class="sub-tab-nav">
      <button class="sub-tab-btn ${sub==='predicate'?'active':''}"
              onclick="switchQuerySubTab('predicate')">Predicate Query</button>
      <button class="sub-tab-btn ${sub==='range'?'active':''}"
              onclick="switchQuerySubTab('range')">Range Scan</button>
      <button class="sub-tab-btn ${sub==='prefix'?'active':''}"
              onclick="switchQuerySubTab('prefix')">Prefix Scan</button>
      ${semanticTab}
    </div>

    <!-- Predicate -->
    <div id="q-predicate" class="sub-panel ${sub==='predicate'?'active':''}">
      <p class="text-muted" style="margin-bottom:10px">
        Indexed fields: <strong>${esc(indexHint)}</strong><br>
        Syntax: <code style="font-family:monospace">status = "active" AND age >= 18</code><br>
        List fields: <code style="font-family:monospace">skills CONTAINS "rust"</code>,
        <code style="font-family:monospace">skills CONTAINS ANY ("rust", "go")</code>,
        <code style="font-family:monospace">skills CONTAINS ALL ("rust", "go")</code>.
        Documents with no value for a field: <code style="font-family:monospace">country IS MISSING</code>
      </p>
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>PREDICATE</label>
          <input type="text" id="q-pred-input" placeholder='status = "active" AND age >= 18' />
        </div>
        <div class="form-group" style="max-width:80px">
          <label>PAGE</label>
          <input type="number" id="q-pred-page" value="1" min="1" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>PAGE SIZE</label>
          <input type="number" id="q-pred-page-size" value="20" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="doPredicateQuery()">Execute</button>
      </div>
      <div id="q-pred-result"></div>
    </div>

    <!-- Range -->
    <div id="q-range" class="sub-panel ${sub==='range'?'active':''}">
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>START KEY <span class="text-muted">(inclusive)</span></label>
          <input type="text" id="q-range-start" placeholder="${docRangeStartPlaceholder(s)}" />
        </div>
        <div class="form-group" style="flex:1">
          <label>END KEY <span class="text-muted">(exclusive, optional)</span></label>
          <input type="text" id="q-range-end" placeholder="leave blank for open scan" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>LIMIT</label>
          <input type="number" id="q-range-limit" value="${qRangeLimit}" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="freshScan('docQueryRange')">Scan</button>
      </div>
      <div id="q-range-result"></div>
    </div>

    <!-- Prefix -->
    <div id="q-prefix" class="sub-panel ${sub==='prefix'?'active':''}">
      <p class="text-muted" style="margin-bottom:10px">
        ${s.key_type === 'str'
          ? `Enter the doc ID prefix as a plain string (e.g. <code style="font-family:monospace">acme-</code> matches <code style="font-family:monospace">acme-1</code>). At most ${MAX_STR_KEY_LEN} UTF-8 bytes — a longer prefix could not match any key.`
          : 'Enter the doc ID prefix as a hex string (e.g. <code style="font-family:monospace">deadbeef</code> or a partial UUID without hyphens).'}
      </p>
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>PREFIX <span class="text-muted">(${s.key_type === 'str' ? 'string' : 'hex bytes'})</span></label>
          <input type="text" id="q-prefix-input" placeholder="${s.key_type === 'str' ? 'e.g. acme-' : 'e.g. deadbeef or 550e8400e29b'}" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>LIMIT</label>
          <input type="number" id="q-prefix-limit" value="${qPrefixLimit}" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="freshScan('docPrefix')">Scan</button>
      </div>
      <div id="q-prefix-result"></div>
    </div>

    <!-- Semantic -->
    <div id="q-semantic" class="sub-panel ${sub==='semantic'?'active':''}">
      <div class="form-group" style="margin-bottom:14px">
        <label>SEARCH QUERY</label>
        <input type="text" id="q-sem-query" placeholder="e.g. senior Rust engineer with distributed systems experience" />
      </div>
      <div class="form-group" style="margin-bottom:14px">
        <label>PREDICATE FILTER <span class="text-muted">(optional)</span></label>
        <input type="text" id="q-sem-pred" placeholder='status = "active"' />
      </div>
      <div class="form-row" style="margin-bottom:14px;align-items:flex-end">
        <div class="form-group" style="max-width:120px">
          <label>TOP-K</label>
          <input type="number" id="q-sem-topk" value="10" min="1" max="100" />
        </div>
        <div class="form-group" style="max-width:80px">
          <label>PAGE</label>
          <input type="number" id="q-sem-page" value="1" min="1" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>PAGE SIZE</label>
          <input type="number" id="q-sem-page-size" value="20" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="doSemanticSearch()">Search</button>
      </div>
      <div id="q-sem-result"></div>
    </div>
  `;
}

function switchQuerySubTab(t) {
  state.querySubTab = t;
  renderQueryTab();
}

function renderKvQueryTab(el, s) {
  const kvRangeLimit  = parseInt(document.getElementById('kv-range-limit')?.value)  || 20;
  const kvPrefixLimit = parseInt(document.getElementById('kv-prefix-limit')?.value) || 20;
  // Normalise sub-tab: only 'range', 'prefix', 'semantic' are valid for KV
  const validKvSubs = ['range', 'prefix', 'semantic'];
  const sub = validKvSubs.includes(state.querySubTab) ? state.querySubTab : 'range';

  const keyPlaceholder = s.key_type === 'int' ? 'e.g. 42' : 'e.g. my-key';

  const semanticTab = s.semantic_search_enabled
    ? `<button class="sub-tab-btn ${sub==='semantic'?'active':''}"
               onclick="switchKvQuerySubTab('semantic')">Semantic Search</button>`
    : '';

  el.innerHTML = `
    <div class="sub-tab-nav">
      <button class="sub-tab-btn ${sub==='range'?'active':''}"
              onclick="switchKvQuerySubTab('range')">Range Scan</button>
      <button class="sub-tab-btn ${sub==='prefix'?'active':''}"
              onclick="switchKvQuerySubTab('prefix')">Prefix Scan</button>
      ${semanticTab}
    </div>

    <!-- Range Scan -->
    <div id="kv-q-range" class="sub-panel ${sub==='range'?'active':''}">
      <p class="text-muted" style="margin-bottom:10px">
        Scan entries whose key falls within [start, end). Leave <em>End</em> blank for an open-ended scan.
        Keys are compared as ${s.key_type === 'int' ? '<strong>integers</strong>' : '<strong>strings</strong>'}.
      </p>
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>START KEY <span class="text-muted">(inclusive)</span></label>
          <input type="${s.key_type === 'int' ? 'number' : 'text'}"
                 id="kv-range-start" placeholder="${keyPlaceholder}" />
        </div>
        <div class="form-group" style="flex:1">
          <label>END KEY <span class="text-muted">(exclusive, optional)</span></label>
          <input type="${s.key_type === 'int' ? 'number' : 'text'}"
                 id="kv-range-end" placeholder="leave blank for open scan" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>LIMIT</label>
          <input type="number" id="kv-range-limit" value="${kvRangeLimit}" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="freshScan('kvRange')">Scan</button>
      </div>
      <div id="kv-range-result"></div>
    </div>

    <!-- Prefix Scan -->
    <div id="kv-q-prefix" class="sub-panel ${sub==='prefix'?'active':''}">
      <p class="text-muted" style="margin-bottom:10px">
        ${s.key_type === 'int'
          ? 'Enter a numeric prefix — returns all integer keys whose decimal representation starts with this string.'
          : 'Enter a string prefix — returns all keys that start with this value.'}
      </p>
      <div class="form-row" style="margin-bottom:14px">
        <div class="form-group" style="flex:1">
          <label>PREFIX</label>
          <input type="text" id="kv-prefix-input"
                 placeholder="${s.key_type === 'int' ? 'e.g. 4 (matches 4, 40, 41…)' : 'e.g. user:'}" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>LIMIT</label>
          <input type="number" id="kv-prefix-limit" value="${kvPrefixLimit}" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="freshScan('kvPrefix')">Scan</button>
      </div>
      <div id="kv-prefix-result"></div>
    </div>

    <!-- Semantic Search -->
    <div id="kv-q-semantic" class="sub-panel ${sub==='semantic'?'active':''}">
      <div class="form-group" style="margin-bottom:14px">
        <label>SEARCH QUERY</label>
        <input type="text" id="kv-sem-query"
               placeholder="e.g. error handling in distributed systems" />
      </div>
      <div class="form-row" style="margin-bottom:14px;align-items:flex-end">
        <div class="form-group" style="max-width:120px">
          <label>TOP-K</label>
          <input type="number" id="kv-sem-topk" value="10" min="1" max="100" />
        </div>
        <div class="form-group" style="max-width:80px">
          <label>PAGE</label>
          <input type="number" id="kv-sem-page" value="1" min="1" />
        </div>
        <div class="form-group" style="max-width:100px">
          <label>PAGE SIZE</label>
          <input type="number" id="kv-sem-page-size" value="20" min="1" max="500" />
        </div>
        <button class="btn btn-accent" onclick="doKvSemanticSearch()">Search</button>
      </div>
      <div id="kv-sem-result"></div>
    </div>
  `;
}

function switchKvQuerySubTab(t) {
  state.querySubTab = t;
  renderQueryTab();
}

async function doKvRangeScan() {
  const start = document.getElementById('kv-range-start').value.trim();
  const end   = document.getElementById('kv-range-end').value.trim() || undefined;
  const limit = parseInt(document.getElementById('kv-range-limit').value) || 20;
  const ns    = state.selectedStore?.namespace;
  const el    = document.getElementById('kv-range-result');
  if (!start || !ns) { toast('Start key is required', 'error'); return; }
  const bad = strKeyIssue(state.selectedStore, start)
           ?? (end ? strKeyIssue(state.selectedStore, end) : null);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data = await Api.kvRangeScan(ns, start, end, currentScanCursor('kvRange'), limit);
    el.innerHTML = renderKvScanResults(data, 'kvRange');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function doKvPrefixScan() {
  const prefix = document.getElementById('kv-prefix-input').value.trim();
  const limit  = parseInt(document.getElementById('kv-prefix-limit').value) || 20;
  const ns     = state.selectedStore?.namespace;
  const el     = document.getElementById('kv-prefix-result');
  if (!prefix || !ns) { toast('Prefix is required', 'error'); return; }
  const bad = strPrefixIssue(state.selectedStore, prefix);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data = await Api.kvPrefixScan(ns, prefix, currentScanCursor('kvPrefix'), limit);
    el.innerHTML = renderKvScanResults(data, 'kvPrefix');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

function renderKvScanResults(data, optsOrScanId) {
  const isCursorMode = typeof optsOrScanId === 'string';
  const isPaginated  = data && !Array.isArray(data) && 'results' in data;
  const results  = isPaginated ? data.results : (Array.isArray(data) ? data : []);
  const pageInfo = (!isCursorMode && isPaginated) ? data : null;
  const nextCursor = isCursorMode ? (data?.next_cursor ?? null) : null;

  if (!results?.length) return '<div class="alert alert-info">No results</div>';

  state._docResults = results;

  const countLabel = (isCursorMode || !pageInfo)
    ? `${results.length} result${results.length === 1 ? '' : 's'}`
    : `${fmt(pageInfo.total)} result${pageInfo.total === 1 ? '' : 's'}`;
  const header = `<div class="results-header"><span class="result-count">${countLabel}</span></div>`;
  const nav = isCursorMode
    ? renderCursorNav(optsOrScanId, nextCursor, results.length)
    : renderPageNav(pageInfo, optsOrScanId);

  const rows = results.map((r, i) => {
    return `
      <tr>
        ${cellVal(r.key)}
        ${cellVal(r.value)}
        <td style="white-space:nowrap">
          <button class="btn btn-xs btn-ghost"
                  onclick="showKvScanResultPayload(${i})">View</button>
        </td>
      </tr>`;
  }).join('');

  return header + nav + `<div class="tbl-wrap"><table class="tbl">
    <thead><tr><th>Key</th><th>Value</th><th></th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function showKvScanResultPayload(idx) {
  const r = state._docResults?.[idx];
  if (!r) return;
  openModal(`
    <div class="modal-title">Entry — ${esc(String(r.key))}</div>
    <div class="json-view" style="max-height:60vh;overflow:auto;padding:12px">${prettyJson({ key: r.key, value: r.value })}</div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Close</button>
    </div>
  `);
}

async function doKvSemanticSearch() {
  const q        = document.getElementById('kv-sem-query').value.trim();
  const topK     = parseInt(document.getElementById('kv-sem-topk').value)      || 10;
  const pageNo   = parseInt(document.getElementById('kv-sem-page').value)      || 1;
  const pageSize = parseInt(document.getElementById('kv-sem-page-size').value) || 20;
  const ns       = state.selectedStore?.namespace;
  const el       = document.getElementById('kv-sem-result');
  if (!q || !ns) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data = await Api.kvSemanticSearch(ns, q, topK, pageNo, pageSize);
    el.innerHTML = renderKvSemanticResults(data, { pageInputId: 'kv-sem-page', actionFn: 'doKvSemanticSearch', pageSize });
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

function renderKvSemanticResults(data, opts) {
  const isPaginated = data && !Array.isArray(data) && 'results' in data;
  const results  = isPaginated ? data.results : data;
  const pageInfo = isPaginated ? data : null;

  const report = renderSearchReport(data);
  if (!results?.length) return report.short + '<div class="alert alert-info">No results</div>';

  state._semanticResults = results;

  const countLabel = pageInfo
    ? `${fmt(pageInfo.total)} result${pageInfo.total === 1 ? '' : 's'}`
    : `${results.length} result${results.length === 1 ? '' : 's'}`;
  const header = report.short + `<div class="results-header"><span class="result-count">${countLabel}</span>${report.line}</div>`;
  const nav = renderPageNav(pageInfo, opts);

  const rows = results.map((r, i) => `
    <tr>
      ${cellVal(r.key)}
      <td style="white-space:nowrap">${r.dot_product.toFixed(4)}</td>
      ${cellVal(r.value)}
      <td style="white-space:nowrap">
        <button class="btn btn-xs btn-ghost"
                onclick="showKvSemanticResultPayload(${i})">View</button>
      </td>
    </tr>`).join('');

  return header + nav + `<div class="tbl-wrap"><table class="tbl">
    <thead><tr>
      <th>Key</th>${scoreHeader()}<th>Value</th><th></th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function showKvSemanticResultPayload(idx) {
  const r = state._semanticResults?.[idx];
  if (!r) return;
  const payload = {
    key:         r.key,
    dot_product: r.dot_product,
    error_bound: r.error_bound,
    value:       r.value ?? null,
  };
  openModal(`
    <div class="modal-title">Full Payload — ${esc(String(r.key))}</div>
    <div class="json-view" style="max-height:60vh;overflow:auto;padding:12px">${prettyJson(payload)}</div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Close</button>
    </div>
  `);
}

async function doPredicateQuery() {
  const pred     = document.getElementById('q-pred-input').value.trim();
  const pageNo   = parseInt(document.getElementById('q-pred-page').value)      || 1;
  const pageSize = parseInt(document.getElementById('q-pred-page-size').value) || 20;
  const ns       = state.selectedStore?.namespace;
  const el       = document.getElementById('q-pred-result');
  if (!pred || !ns) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data   = await Api.query(ns, pred, pageNo, pageSize);
    el.innerHTML = renderDocResults(data, { pageInputId: 'q-pred-page', actionFn: 'doPredicateQuery', pageSize });
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function doQueryRangeScan() {
  const start = document.getElementById('q-range-start').value.trim();
  const end   = document.getElementById('q-range-end').value.trim() || undefined;
  const limit = parseInt(document.getElementById('q-range-limit').value) || 20;
  const ns    = state.selectedStore?.namespace;
  const el    = document.getElementById('q-range-result');
  if (!start || !ns) { toast('Start key is required', 'error'); return; }
  const bad = strKeyIssue(state.selectedStore, start)
           ?? (end ? strKeyIssue(state.selectedStore, end) : null);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data   = await Api.rangeScan(ns, start, end, currentScanCursor('docQueryRange'), limit);
    el.innerHTML = renderDocResults(data, 'docQueryRange');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function doPrefixScan() {
  const prefix = document.getElementById('q-prefix-input').value.trim();
  const limit  = parseInt(document.getElementById('q-prefix-limit').value) || 20;
  const ns     = state.selectedStore?.namespace;
  const el     = document.getElementById('q-prefix-result');
  if (!prefix || !ns) { toast('Prefix is required', 'error'); return; }
  const bad = strPrefixIssue(state.selectedStore, prefix);
  if (bad) { el.innerHTML = `<div class="alert alert-error">${esc(bad)}</div>`; return; }
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data   = await Api.prefixScan(ns, prefix, currentScanCursor('docPrefix'), limit);
    el.innerHTML = renderDocResults(data, 'docPrefix');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function doSemanticSearch() {
  const q        = document.getElementById('q-sem-query').value.trim();
  const pred     = document.getElementById('q-sem-pred').value.trim() || undefined;
  const topK     = parseInt(document.getElementById('q-sem-topk').value)      || 10;
  const pageNo   = parseInt(document.getElementById('q-sem-page').value)      || 1;
  const pageSize = parseInt(document.getElementById('q-sem-page-size').value) || 20;
  const ns       = state.selectedStore?.namespace;
  const el       = document.getElementById('q-sem-result');
  if (!q || !ns) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const data = pred
      ? await Api.semanticSearchFiltered(ns, q, pred, topK, pageNo, pageSize)
      : await Api.semanticSearch(ns, q, topK, pageNo, pageSize);
    el.innerHTML = renderSemanticResults(data, { pageInputId: 'q-sem-page', actionFn: 'doSemanticSearch', pageSize });
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

// ── Result rendering ──────────────────────────────────────────────────────────
function cellVal(rawVal) {
  if (rawVal == null) return `<td class="cell-clip"><span class="text-muted">—</span></td>`;
  const str = typeof rawVal === 'object' ? JSON.stringify(rawVal, null, 2) : String(rawVal);
  return `<td class="cell-clip" title="${esc(str)}" onclick="showCellPopup(this)">${esc(str)}</td>`;
}

function showCellPopup(td) {
  const val = esc(td.getAttribute('title') ?? '');
  openModal(`
    <div class="modal-title">Cell Value</div>
    <div class="json-view" style="max-height:60vh;overflow:auto;padding:12px;white-space:pre-wrap;word-break:break-all">${val}</div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Close</button>
    </div>
  `);
}

function setPageAndRun(inputId, page, fnName) {
  const input = document.getElementById(inputId);
  if (input) input.value = Math.max(1, page);
  if (typeof window[fnName] === 'function') window[fnName]();
}

function renderPageNav(pageInfo, opts) {
  if (!pageInfo || !opts?.pageInputId || !opts?.actionFn) return '';
  const p = pageInfo.page_no;
  const totalPages = opts.pageSize > 0 ? Math.ceil(pageInfo.total / opts.pageSize) : null;
  const isFirst = p <= 1;
  const isLast  = totalPages != null ? p >= totalPages : false;
  const label = totalPages
    ? `Page ${p} of ${totalPages} &nbsp;·&nbsp; ${fmt(pageInfo.total)} total`
    : `Page ${p} &nbsp;·&nbsp; ${fmt(pageInfo.total)} total`;
  return `
    <div class="pagination-nav">
      <button class="pagination-btn" ${isFirst ? 'disabled' : ''}
              onclick="setPageAndRun('${opts.pageInputId}', ${p - 1}, '${opts.actionFn}')">← Prev</button>
      <span class="page-label">${label}</span>
      <button class="pagination-btn" ${isLast ? 'disabled' : ''}
              onclick="setPageAndRun('${opts.pageInputId}', ${p + 1}, '${opts.actionFn}')">Next →</button>
    </div>`;
}

function renderCursorNav(scanId, nextCursor, count) {
  state._nextCursors[scanId] = nextCursor;
  const isFirst = isScanFirstPage(scanId);
  const hasNext = nextCursor != null;
  const label   = `Page ${getScanPageNum(scanId)} &nbsp;·&nbsp; ${count} shown`;
  return `
    <div class="pagination-nav">
      <button class="pagination-btn" ${isFirst ? 'disabled' : ''}
              onclick="scanPrev('${scanId}')">← Prev</button>
      <span class="page-label">${label}</span>
      <button class="pagination-btn" ${!hasNext ? 'disabled' : ''}
              onclick="scanNext('${scanId}')">Next →</button>
    </div>`;
}

// How a semantic search reached its answer, from the response's `probe` (how
// far it read the index) and, for a filtered search, `filter` (how it applied
// the predicate). `probe` is null when the search read no posting: the exact
// path, which scores every match directly. A short pool (`complete: false`)
// gets a note of its own, unless the search then scored every match: the
// results are the best of fewer candidates than the store asks Pass 1 for,
// while postings it did not read could hold more.
const FILTER_PATH_TIP = {
  exact: 'Every matching document was scored directly; the index was not read.',
  inline: 'The index was read, and the predicate checked on each chunk read.',
  inline_then_exact: 'The index was read first, but the matches lay too sparsely near the query, so every matching document was scored directly instead.',
};

// The score column of semantic results. Under a store's `chunk_weight` the
// score is no longer the whole document's alone, so the tooltip says what it is.
function scoreHeader() {
  const w = state.selectedStore?.vector_index?.search?.chunk_weight ?? 0;
  const tip = w > 0
    ? `What results are ranked by: ${+((1 - w) * 100).toFixed(2)}% the whole document's estimated similarity to the query, ${+(w * 100).toFixed(2)}% its best-matching chunk's (this store's chunk_weight is ${w}).`
    : 'What results are ranked by: the whole document\'s estimated similarity to the query (higher = more similar).';
  return `<th title="${esc(tip)}">Dot Product</th>`;
}

function renderSearchReport(data) {
  const p = data?.probe, f = data?.filter;
  const parts = [];
  if (f) {
    parts.push(`<span title="${esc(FILTER_PATH_TIP[f.strategy] ?? '')}">filter ${esc(f.strategy)}, ${fmt(f.matches)} match${f.matches === 1 ? '' : 'es'}</span>`);
  }
  if (p) {
    const tip = `The ${p.strategy} probe read the ${fmt(p.postings_read)} nearest postings (clusters) in ${fmt(p.waves)} wave${p.waves === 1 ? '' : 's'}, `
      + `${fmt(p.entries_read)} entries (one document's chunks in one posting), and found ${fmt(p.candidates)} candidate documents; `
      + 'Pass 2 re-ranks the best first_pass_top_k of them. A second wave happens only when the nearest max_probes postings held too few.';
    parts.push(`<span title="${esc(tip)}">read ${fmt(p.postings_read)} posting${p.postings_read === 1 ? '' : 's'} in ${fmt(p.waves)} wave${p.waves === 1 ? '' : 's'}, ${fmt(p.candidates)} candidate${p.candidates === 1 ? '' : 's'}</span>`);
  }
  const line = parts.length ? `<span class="result-count">${parts.join(' &nbsp;·&nbsp; ')}</span>` : '';
  // After a switch to the exact path every match was scored, so a short read no longer matters.
  const scoredAll = f && (f.strategy === 'exact' || f.strategy === 'inline_then_exact');
  const short = p && p.complete === false && !scoredAll ? `
    <div class="alert alert-info">
      Pass 1 found ${fmt(p.candidates)} candidate${p.candidates === 1 ? '' : 's'}, fewer than the store's
      <span class="text-mono">first_pass_top_k</span>, and stopped with postings left unread:
      ${p.strategy === 'fixed'
        ? 'the <span class="text-mono">fixed</span> probe strategy reads only <span class="text-mono">max_probes</span> postings.'
        : 'it reached <span class="text-mono">probe_ceiling</span>.'}
      Documents in the unread postings are missing from these results.
    </div>` : '';
  return { line, short };
}

// A query answer is only as complete as the indices it read. When the response
// names degraded fields, the results may be MISSING rows — say so above them
// rather than letting a short answer pass for a complete one. Only fields this
// predicate actually touched are listed, so the warning is specific to the
// query, not to the namespace.
//
// Scans (range/prefix) never carry the field, so this renders nothing for them.
function renderDegradedBanner(data) {
  const fields = data?.degraded_fields ?? [];
  if (!fields.length) return '';
  const list = fields.map(f => `<span class="text-mono">${esc(f)}</span>`).join(', ');
  return `
    <div class="alert alert-warning">
      ⚠ <strong>Results may be incomplete.</strong>
      ${fields.length === 1 ? 'The index for' : 'The indices for'} ${list}
      ${fields.length === 1 ? 'is' : 'are'} either still being built or known to be missing
      updates, so matching documents may be absent from this answer.
      A build fills in by itself (see <strong>Admin → Field Indexes → Active Index Builds</strong>);
      a gap is repaired from <strong>Field Index Health</strong> on the same page. Then re-run the query.
    </div>`;
}

function renderDocResults(data, optsOrScanId) {
  const isCursorMode = typeof optsOrScanId === 'string';
  const isPaginated  = data && !Array.isArray(data) && 'results' in data;
  const results  = isPaginated ? data.results : (Array.isArray(data) ? data : []);
  const pageInfo = (!isCursorMode && isPaginated) ? data : null;
  const nextCursor = isCursorMode ? (data?.next_cursor ?? null) : null;

  // Before the empty check: "no results" from a degraded index is exactly the
  // case the caller must not read as "nothing matched".
  const degraded = renderDegradedBanner(data);

  if (!results?.length) return degraded + '<div class="alert alert-info">No results</div>';

  // Persist so the popup callback can look up by row index
  state._docResults = results;

  const s           = state.selectedStore;
  const indexFields = (s?.indices    ?? []).map(ix => ix.field);
  const attrFields  = (s?.attributes ?? []).map(a  => a.name);
  const allFields   = [...indexFields, ...attrFields];

  const countLabel = (isCursorMode || !pageInfo)
    ? `${results.length} result${results.length === 1 ? '' : 's'}`
    : `${fmt(pageInfo.total)} result${pageInfo.total === 1 ? '' : 's'}`;
  const header = `<div class="results-header">
    <span class="result-count">${countLabel}</span></div>`;

  const nav = isCursorMode
    ? renderCursorNav(optsOrScanId, nextCursor, results.length)
    : renderPageNav(pageInfo, optsOrScanId);

  const fieldHeaders = allFields.map(f => `<th>${esc(f)}</th>`).join('');

  const rows = results.map((r, i) => {
    const doc = r.doc ?? {};
    const fieldCells = allFields.map(f => cellVal(doc[f] ?? null)).join('');
    return `
      <tr>
        ${cellVal(r.id)}
        ${fieldCells}
        <td style="white-space:nowrap">
          <button class="btn btn-xs btn-ghost"
                  onclick="showDocResultPayload(${i})">View JSON</button>
        </td>
      </tr>`;
  }).join('');

  return degraded + header + nav + `<div class="tbl-wrap"><table class="tbl">
    <thead><tr>
      <th style="min-width:100px">Document ID</th>
      ${fieldHeaders}
      <th></th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function showDocResultPayload(idx) {
  const r = state._docResults?.[idx];
  if (!r) return;
  openModal(`
    <div class="modal-title">Document — ${esc(String(r.id))}</div>
    <div class="json-view" style="max-height:60vh;overflow:auto;padding:12px">${prettyJson(r.doc)}</div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Close</button>
    </div>
  `);
}

function renderSemanticResults(data, opts) {
  const isPaginated = data && !Array.isArray(data) && 'results' in data;
  const results  = isPaginated ? data.results : data;
  const pageInfo = isPaginated ? data : null;

  // Filtered search carries the same signal: a degraded predicate index means
  // the ANN candidates were filtered against a short allow-list, so a nearest
  // neighbour can be dropped even though its vector is perfectly healthy.
  const report = renderSearchReport(data);
  const degraded = renderDegradedBanner(data) + report.short;
  const reportLine = report.line;

  if (!results?.length) {
    const reportHeader = reportLine ? `<div class="results-header"><span></span>${reportLine}</div>` : '';
    return degraded + reportHeader + '<div class="alert alert-info">No results</div>';
  }

  // Persist results so the popup callback can access them by index
  state._semanticResults = results;

  const s           = state.selectedStore;
  const indexFields = (s?.indices    ?? []).map(ix => ix.field);
  const attrFields  = (s?.attributes ?? []).map(a  => a.name);
  const allFields   = [...indexFields, ...attrFields];

  const countLabel = pageInfo
    ? `${fmt(pageInfo.total)} result${pageInfo.total === 1 ? '' : 's'}`
    : `${results.length} result${results.length===1?'':'s'}`;
  const header = `<div class="results-header">
    <span class="result-count">${countLabel}</span>${reportLine}</div>`;

  const nav = renderPageNav(pageInfo, opts);

  const fieldHeaders = allFields.map(f => `<th>${esc(f)}</th>`).join('');

  const rows = results.map((r, i) => {
    let docObj = {};
    if (r.document) {
      if (typeof r.document === 'string') {
        try { docObj = JSON.parse(r.document); } catch { /* leave empty */ }
      } else {
        docObj = r.document;
      }
    }
    const fieldCells = allFields.map(f => cellVal(docObj[f] ?? null)).join('');
    return `
      <tr>
        ${cellVal(r.id)}
        <td style="white-space:nowrap">${r.dot_product.toFixed(4)}</td>
        ${fieldCells}
        <td style="white-space:nowrap">
          <button class="btn btn-xs btn-ghost"
                  onclick="showSemanticResultPayload(${i})">View JSON</button>
        </td>
      </tr>`;
  }).join('');

  return degraded + header + nav + `<div class="tbl-wrap"><table class="tbl">
    <thead><tr>
      <th style="min-width:100px">Document ID</th>${scoreHeader()}
      ${fieldHeaders}
      <th></th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function showSemanticResultPayload(idx) {
  const r = state._semanticResults?.[idx];
  if (!r) return;

  let docObj = r.document;
  if (typeof docObj === 'string') {
    try { docObj = JSON.parse(docObj); } catch { /* keep as string */ }
  }

  const payload = {
    id:          r.id,
    dot_product: r.dot_product,
    error_bound: r.error_bound,
    document:    docObj ?? null,
  };

  openModal(`
    <div class="modal-title">Full Payload — ${esc(String(r.id))}</div>
    <div class="json-view" style="max-height:60vh;overflow:auto;padding:12px">${prettyJson(payload)}</div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Close</button>
    </div>
  `);
}

// ── Admin tab ─────────────────────────────────────────────────────────────────
// One sub-tab per concern. Index work is split by index kind: Field Indexes and
// Vector Indexes each hold the all-stores view and the selected store's detail.
const ADMIN_TABS = [
  ['storage', 'Storage',        null],
  ['ops',     'Ops Metrics',    null],
  ['field',   'Field Indexes',  'Field-index builds, health, waste and per-store operations'],
  ['vector',  'Vector Indexes', 'All vector stores, and the selected store in detail: queue, rebuild, partition, code metrics, postings, history and settings'],
  ['lifecycle', 'Lifecycle', 'Index jobs (running and ended, with cancel) and the lifecycle audit log, for the selected store or every store'],
  ['maintenance', 'System Maintenance', 'Server-wide maintenance actions: GC, WAL GC, LSM compaction, field index checkpoint, query-cache clear'],
];

function loadAdminSubTab(tab) {
  if (tab === 'storage')     return loadAdminStoragePanel();
  if (tab === 'ops')         return loadAdminOpsPanel();
  if (tab === 'field')       return loadAdminFieldPanel();
  if (tab === 'maintenance') return loadAdminMaintenancePanel();
  if (tab === 'lifecycle')   return loadAdminLifecyclePanel();
  return renderVectorIndexesTab();
}

const SYSTEM_FIELD_TAB_REASON = 'System namespaces have no field indexes. Clear the selection (×) or select a user store to see field indexes.';

/** Field indexes do not apply to a selected system namespace. */
const adminSubTabOff = (id) => id === 'field' && isSystemStore();

async function renderAdminTab() {
  if (!ADMIN_TABS.some(([id]) => id === state.adminTab) || adminSubTabOff(state.adminTab)) state.adminTab = 'storage';
  const el = document.getElementById('tab-admin');
  el.innerHTML = `
    <div class="sub-tab-nav admin-inner-nav">
      ${ADMIN_TABS.map(([id, label, title]) => {
        const off = adminSubTabOff(id);
        const tip = off ? SYSTEM_FIELD_TAB_REASON : title;
        return `
        <button class="sub-tab-btn ${state.adminTab === id ? 'active' : ''}"
                data-admin-tab="${id}" onclick="switchAdminTab('${id}')"
                ${off ? 'disabled' : ''} ${tip ? `title="${esc(tip)}"` : ''}>${label}</button>`;
      }).join('')}
    </div>
    ${ADMIN_TABS.map(([id]) => `
      <div id="admin-${id}-panel" class="sub-panel ${state.adminTab === id ? 'active' : ''}">
        <div class="spinner"></div>
      </div>`).join('')}
  `;
  await loadAdminSubTab(state.adminTab);
}

function switchAdminTab(tab) {
  if (adminSubTabOff(tab)) return;
  state.adminTab = tab;
  document.querySelectorAll('[data-admin-tab]').forEach(b => {
    b.classList.toggle('active', b.dataset.adminTab === tab);
  });
  ADMIN_TABS.forEach(([id]) => {
    document.getElementById(`admin-${id}-panel`)?.classList.toggle('active', id === tab);
  });
  loadAdminSubTab(tab);
}

/** A namespace table cell that selects the store in the sidebar. */
function nsCell(ns, type = 'doc') {
  return `<td class="text-mono ns-cell" title="Select ${esc(ns)} in the sidebar"
              onclick="selectStore('${esc(ns)}', '${type}')">${esc(ns)}</td>`;
}

/**
 * The panel to show when the sidebar's selection has nothing for an index tab,
 * or null when it does (or nothing is selected). `has(store)` says whether a
 * user store has that kind of index.
 */
function indexTabEmptyHtml(kind, has) {
  const s = state.selectedStore;
  if (!s) return null;
  if (!isSystemStore() && has(s)) return null;
  const why = isSystemStore()
    ? `<strong>${esc(s.namespace)}</strong> is a system namespace: it has no ${kind}.`
    : `<strong>${esc(s.namespace)}</strong> has no ${kind}.`;
  return `<div class="welcome"><p class="welcome-icon">∅</p><p>${why}</p>
    <p class="text-muted">Select another store in the sidebar, or clear the selection (×) to see every store.</p></div>`;
}

/** A user doc store with at least one field index. */
const hasFieldIndexes = (s) => state.selectedStoreType === 'doc' && (s.indices?.length ?? 0) > 0;

// ── Admin storage panel ───────────────────────────────────────────────────────
async function loadAdminStoragePanel() {
  const panel = document.getElementById('admin-storage-panel');
  if (!panel) return;
  panel.innerHTML = `
    ${guideStorage()}
    <div class="section">
      <div class="section-header"><span class="section-title">SCHEMA MANAGEMENT</span></div>
      <div class="admin-actions">
        <button class="btn btn-ghost" onclick="adminImportSchema()">⬆ Import Schema</button>
      </div>
      <input type="file" id="admin-import-file" accept=".json,application/json" style="display:none"
             onchange="adminImportSchemaFile(this)">
      <div id="admin-import-result"></div>
    </div>
    <div class="admin-actions">
      <button class="btn btn-secondary" style="margin-left:auto" onclick="adminRefresh()">↻ Refresh Stats</button>
    </div>
    <div id="admin-storage-stats"><div class="spinner"></div></div>
  `;
  await loadStorageStats();
}

// ── Admin system-maintenance panel ──────────────────────────────────────────────
// Actions that act on the whole server, every namespace at once. The background
// workers run each of them on their own schedule; these run one now.
const SYSTEM_FIELD_ACTION_REASON = 'System namespaces have no field indexes. Clear the selection (×) or select a user store to run a field index checkpoint.';

const MAINTENANCE_ACTIONS = [
  { label: '⚡ Trigger GC', fn: 'adminTriggerGc()', title: 'Value-log GC',
    tip: 'POST /admin/storage/gc — reclaim value-log garbage in every namespace now. The GC worker does this every value_log_gc_interval_secs for namespaces over value_log_waste_threshold.',
    text: 'Rewrites every value-log segment whose garbage is over segment_gc_threshold, in every namespace, without waiting for a namespace to reach its GC trigger. Waits for the result and reports what each namespace reclaimed.' },
  { label: '⚡ Trigger WAL GC', fn: 'adminTriggerWalGc()', title: 'WAL GC',
    tip: 'POST /admin/storage/gc/wal — delete WAL segments that are no longer needed for recovery. The WAL GC worker does this every wal_gc_interval_secs.',
    text: 'Deletes write-ahead-log segments wholly below the cut (every entry in them is in an SSTable) that every field index has checkpointed past.' },
  { label: '⚡ Compact LSM', fn: 'adminCompact()', title: 'LSM compaction',
    tip: 'POST /admin/storage/compact — merge pending LSM files in every namespace now. The compaction worker does this whenever a memtable fills, and every lsm_compaction_interval_secs.',
    text: 'Flushes sealed memtables and merges level-0 files into level 1, in every namespace.' },
  { label: '⚡ Field Index Checkpoint', fn: 'adminIndexCheckpoint(this)', title: 'Field index checkpoint', fieldIndex: true,
    tip: 'POST /admin/storage/index-checkpoint — make every field index durable now and compact bitmap stores over index_blob_waste_threshold. The checkpoint worker does this every index_checkpoint_interval_ms.',
    text: 'Writes every field index and row map to disk, and compacts any field-index bitmap store over the waste threshold. Runs in the background, one run at a time; progress is in the server log.' },
  { label: '🗑 Clear Query Cache', fn: 'adminClearQueryCache()', title: 'Clear query-embedding cache', danger: true,
    tip: 'DELETE /admin/indices/vector/query-cache — delete every cached query embedding, for all stores. Cannot be undone; entries otherwise expire after query_embedding_cache_ttl_secs.',
    text: 'Removes every cached query embedding (shared by all semantic-search stores). Later searches re-embed their query once, so the first searches are slower, and recall checks have fewer cached queries to sample until they refill.' },
];

function loadAdminMaintenancePanel() {
  const panel = document.getElementById('admin-maintenance-panel');
  if (!panel) return;
  panel.innerHTML = `
    ${guideMaintenance()}
    <div class="section">
      <div class="section-header"><span class="section-title">SYSTEM MAINTENANCE</span></div>
      <div class="maint-list">
        ${MAINTENANCE_ACTIONS.map(a => {
          // Field-index actions do not apply to a selected system namespace.
          const off = a.fieldIndex && isSystemStore();
          return `
          <div class="maint-row">
            <div><div class="maint-title">${esc(a.title)}</div>
              <div class="text-muted maint-text">${esc(a.text)}</div></div>
            <button class="btn ${a.danger ? 'btn-danger' : 'btn-ghost'}" onclick="${a.fn}"
                    ${off ? 'disabled' : ''} title="${esc(off ? SYSTEM_FIELD_ACTION_REASON : a.tip)}">${a.label}</button>
          </div>`;
        }).join('')}
      </div>
      <div id="admin-action-result"></div>
    </div>`;
}

// ── Admin ops-metrics panel ─────────────────────────────────────────────────────
async function loadAdminOpsPanel() {
  const panel = document.getElementById('admin-ops-panel');
  if (!panel) return;
  panel.innerHTML = `
    ${guideOps()}
    <div id="ophist-section">${renderOpsHistorySection()}</div>

    <div class="section">
      <div class="section-header"><span class="section-title">COUNTERS SINCE STARTUP</span></div>
      <div class="admin-actions">
        <button class="btn btn-secondary" onclick="loadOpsMetrics()">↻ Refresh Counters</button>
      </div>
      <div class="text-muted" style="font-size:12px;margin-top:6px">
        Running totals since the server started, kept in memory and reset to zero on restart
        (some are raised by recovery work on the way up). Their rates are charted above.
        Hover any label for what it measures.
      </div>
    </div>

    <div class="ops-metrics-cols">
      <div class="ops-metrics-col">
        <div class="section-header" style="margin-top:4px">
          <span class="section-title">ENGINE-WIDE</span>
        </div>
        <div class="text-muted" style="font-size:12px;margin-bottom:8px">
          Sum of every namespace plus engine-global WAL-GC, vector index WAL and retired-namespace totals.
        </div>
        <div id="admin-ops-metrics"><div class="spinner"></div></div>
      </div>

      <div class="ops-metrics-col">
        <div class="section-header" style="margin-top:4px">
          <span class="section-title">PER-NAMESPACE${state.selectedStore ? `: ${esc(state.selectedStore.namespace.toUpperCase())}` : ''}</span>
        </div>
        <div class="text-muted" style="font-size:12px;margin-bottom:8px">
          Counters for the store selected in the sidebar. WAL-GC and the vector index WAL are engine-global
          (not attributable to a namespace) and are shown in the engine-wide panel beside this one.
        </div>
        <div id="admin-ops-metrics-ns"><div class="spinner"></div></div>
      </div>
    </div>
  `;
  await Promise.all([startOpsHistory(), loadOpsMetrics()]);
}

async function loadOpsMetrics() {
  const engineArea = document.getElementById('admin-ops-metrics');
  const nsArea     = document.getElementById('admin-ops-metrics-ns');
  if (engineArea) engineArea.innerHTML = '<div class="spinner"></div>';
  if (nsArea)     nsArea.innerHTML     = '<div class="spinner"></div>';

  const [engineRes, nsRes] = await Promise.allSettled([
    Api.opsMetrics(),
    Api.opsMetricsByNamespace(),
  ]);

  if (engineArea) {
    engineArea.innerHTML = engineRes.status === 'fulfilled'
      ? renderOpsMetricsHtml(engineRes.value)
      : `<div class="alert alert-error">Failed to load engine ops metrics: ${esc(engineRes.reason?.message)}</div>`;
  }

  if (nsRes.status === 'fulfilled') {
    state.opsByNamespace = nsRes.value ?? [];
    renderOpsNsMetrics();
  } else if (nsArea) {
    state.opsByNamespace = [];
    nsArea.innerHTML = `<div class="alert alert-error">Failed to load per-namespace ops metrics: ${esc(nsRes.reason?.message)}</div>`;
  }
}

function renderOpsNsMetrics() {
  const nsArea = document.getElementById('admin-ops-metrics-ns');
  if (!nsArea) return;
  const ns = state.selectedStore?.namespace;
  const entry = ns != null ? state.opsByNamespace.find(e => e.namespace === ns) : null;
  nsArea.innerHTML = entry
    ? renderOpsMetricsHtml(entry, { perNamespace: true })
    : `<div class="text-muted" style="font-size:13px">${ns != null
        ? `No counters for ${esc(ns)} yet.`
        : 'Select a store in the sidebar to see its counters.'}</div>`;
}

function renderOpsMetricsHtml(m, opts = {}) {
  const perNs = opts.perNamespace === true;
  const r = m.reads ?? {}, l = m.lsm_lookups ?? {}, w = m.writes ?? {},
        c = m.compaction ?? {}, g = m.gc ?? {};

  const ratioPct = (x) => `${((x ?? 0) * 100).toFixed(1)}%`;
  const ratioCls = (x, warnBelow) => (x ?? 0) >= warnBelow ? 'good' : (x ?? 0) >= warnBelow * 0.6 ? 'warn' : 'bad';
  const row = (k, v, cls, tip) => `<div class="stat-row"><span class="stat-key"${tip ? ` title="${esc(tip)}"` : ''}>${k}</span>
    <span class="stat-val ${cls ?? ''}">${v}</span></div>`;
  const bar = (ratio, label) => `
    <div style="margin:6px 0 10px">
      <div class="progress-wrap" style="height:10px">
        <div class="progress-bar" style="width:${Math.min((ratio ?? 0) * 100, 100)}%;
             background:${(ratio ?? 0) >= 0.8 ? 'var(--success)' : (ratio ?? 0) >= 0.5 ? 'var(--warning)' : 'var(--error)'}">
        </div>
      </div>
      <div class="progress-label">${label}</div>
    </div>`;

  const apFailCls = (w.apply_failures ?? 0) > 0 ? 'bad' : 'good';

  return `
    <div class="admin-grid">
      <div class="admin-card">
        <div class="admin-card-title" title="User-facing read path. In-memory counters, reset to zero on restart.">READS</div>
        ${bar(r.read_hit_ratio, `${ratioPct(r.read_hit_ratio)} hit ratio`)}
        ${row('Reads', fmt(r.reads), '', 'User-facing point reads (GET by key) since startup.')}
        ${row('Hits', fmt(r.read_hits), 'good', 'Reads that found a live value.')}
        ${row('Misses', fmt(r.read_misses), (r.read_misses ?? 0) > 0 ? 'warn' : '', 'Reads that found nothing — absent or tombstoned key.')}
        ${row('Hit Ratio', ratioPct(r.read_hit_ratio), ratioCls(r.read_hit_ratio, 0.8), 'Hits / Reads.')}
        ${row('Scans', fmt(r.scans), '', 'Multi-key scans (range / prefix) executed.')}
        ${row('Scan Rows', fmt(r.scan_rows), '', 'Total rows returned across all scans.')}
      </div>

      <div class="admin-card">
        <div class="admin-card-title" title="Internal LSM-tree probes behind the read path. In-memory, reset on restart.">LSM LOOKUPS</div>
        ${bar(l.fast_path_hit_ratio, `${ratioPct(l.fast_path_hit_ratio)} fast-path`)}
        ${row('Lookups', fmt(l.lookups), '', 'LSM point lookups. ≥ Reads — also counts GC-validation reads and WAL-replay probes (so it jumps after a restart).')}
        ${row('Fast-path Hits', fmt(l.fast_path_hits), 'good', 'Lookups answered by the active memtable, so no lower layer was read.')}
        ${row('Fast-path Ratio', ratioPct(l.fast_path_hit_ratio), ratioCls(l.fast_path_hit_ratio, 0.5), 'Fast-path Hits / Lookups.')}
        ${row('L0 Probes', fmt(l.l0_probes), '', 'Lookups that scanned at least one L0 SSTable.')}
        ${row('L1 Probes', fmt(l.l1_probes), '', 'Lookups that scanned the L1 SSTable: no newer layer held the key, and the L1 file\'s key range and bloom filter did not rule it out.')}
        ${row('Bloom Rejects', fmt(l.bloom_rejects), '', 'L1 lookups short-circuited by the bloom filter ("definitely absent") — work avoided.')}
        ${row('L0 Bloom Rejects', fmt(l.l0_bloom_rejects), '', 'L0 files a lookup skipped without reading: the key is outside the file\'s key range, or its bloom filter says "definitely absent" — work avoided.')}
        ${row('Sparse Hint Rejects', fmt(l.sparse_hint_rejects), (l.sparse_hint_rejects ?? 0) > 0 ? 'warn' : '', 'Lookups whose sparse-index hint failed validation, so the scan restarted from the top of the file. Answers stay correct, only slower. A few are expected briefly for L1 during a compaction; a steady climb means the index offsets are wrong.')}
      </div>

      <div class="admin-card">
        <div class="admin-card-title" title="Write path throughput and durability cost. In-memory, reset on restart.">WRITES</div>
        ${row('Puts', fmt(w.puts), '', 'WAL-backed upserts applied.')}
        ${row('Deletes', fmt(w.deletes), '', 'WAL-backed deletes applied.')}
        ${row('No-WAL Puts', fmt(w.no_wal_puts), '', 'Upserts written bypassing every log (skip_wal — the query-embedding cache). Vector payloads and partition-maintenance copies are not counted here: they go to the vector index WAL.')}
        ${row('No-WAL Deletes', fmt(w.no_wal_deletes), '', 'Deletes written bypassing the WAL (delete_no_wal callers).')}
        ${row('WAL Appended', fmtBytes(w.wal_bytes_appended), '', 'Total bytes appended to the WAL.')}
        ${row('WAL Writes', fmt(w.wal_writes), '', 'WAL-backed writes. Each returned only once a WAL fsync covered it.')}
        ${row('Commit Rounds', fmt(w.wal_commit_rounds), '', 'Main-WAL fsyncs. Concurrent writes share one (group commit), so this is the durability cost of writes. Engine-wide only: 0 on a per-namespace view.')}
        ${row('Writes / Round', w.writes_per_commit_round != null ? w.writes_per_commit_round.toFixed(1) : '—', '', 'Writes one fsync covered, on average. 1 means writes arrived one at a time; higher means concurrent writes shared fsyncs.')}
        ${row('Apply Failures', fmt(w.apply_failures), apFailCls, 'In-memory applies that failed after retry. Data is still durable in the WAL.')}
      </div>

      <div class="admin-card">
        <div class="admin-card-title" title="LSM memtable flushes and level compactions. In-memory, reset on restart.">COMPACTION</div>
        ${row('Memtable Flushes', fmt(c.memtable_flushes), '', 'Memtable → L0 SSTable flushes.')}
        ${row('L0→L1 Compactions', fmt(c.l0_l1_compactions), '', 'L0 → L1 compactions run.')}
        ${row('Bytes Merged', fmtBytes(c.compaction_bytes_merged), '', 'Total bytes merged during compactions.')}
        ${row('Duration', fmtMillis(c.compaction_duration_ms), '', 'Cumulative time spent compacting.')}
      </div>

      <div class="admin-card">
        <div class="admin-card-title" title="Value-log and WAL space reclamation. In-memory, reset on restart.">GARBAGE COLLECTION</div>
        ${row('VLog GC Runs', fmt(g.vlog_gc_runs), '', 'Value-log GC passes run.')}
        ${row('VLog GC Duration', fmtMillis(g.vlog_gc_duration_ms), '', 'Cumulative value-log GC time.')}
        ${row('VLog Segments Reclaimed', fmt(g.vlog_segments_reclaimed), '', 'Value-log segment files unlinked whole by GC.')}
        ${row('VLog Bytes Reclaimed', fmtBytes(g.vlog_gc_bytes_reclaimed), '', 'Bytes handed back to the filesystem by unlinking those segments.')}
        ${row('VLog Bytes Rewritten', fmtBytes(g.vlog_gc_bytes_rewritten), '', 'Bytes of survivors GC rewrote to relocate them out of the segments it collected — the cost of the work.')}
        ${row('VLog Write Amp', fmtWriteAmp(g.vlog_gc_write_amplification), writeAmpClass(g.vlog_gc_write_amplification),
              'Rewritten / reclaimed. Well below 1× is healthy — GC frees far more than it rewrites. Above 1× it is relocating more data than it frees (the segments it picks are mostly survivors); page_gc_threshold is the knob. Blank until GC has reclaimed anything.')}
        ${perNs
          ? `<div class="stat-row text-muted" style="font-size:12px"><span>WAL GC is engine-global — see the engine-wide panel.</span></div>`
          : `${row('WAL GC Runs', fmt(g.wal_gc_runs), '', 'WAL GC passes run.')}
        ${row('WAL Segments Deleted', fmt(g.wal_segments_deleted), '', 'WAL segments reclaimed by GC.')}`}
      </div>

      ${renderVectorIndexWalMetricsCard(m.vector_index_wal, row, perNs)}

      ${perNs ? '' : renderIndexWriteBufferCard(m.index_overlay, row)}

      ${perNs ? '' : `<div class="admin-card">
        <div class="admin-card-title">UPTIME</div>
        ${row('Since Startup', fmtUptime(m.uptime_s), '', 'Seconds since the server process started.')}
      </div>`}
    </div>
  `;
}

// Vector index WAL counters (`vector_index_wal`). The vector worker logs its
// chunk and whole-document codes there, and partition maintenance its
// per-document writes; each makes a batch durable with one sync, and syncs that
// arrive together share one fsync. The counters are engine-global:
// a per-namespace body reports zeros, so that column shows a pointer instead.
// Absent on a server without the log — the card is then hidden.
function renderVectorIndexWalMetricsCard(v, row, perNs) {
  if (!v) return '';
  const title = `<div class="admin-card-title" title="The log the vector worker writes its codes to, and partition maintenance its per-document writes; one sync per batch makes them durable. In-memory, reset on restart.">VECTOR INDEX WAL</div>`;
  if (perNs) {
    return `<div class="admin-card">${title}
      <div class="stat-row text-muted" style="font-size:12px"><span>The vector index WAL is engine-global — see the engine-wide panel.</span></div>
    </div>`;
  }
  const apf = v.appends_per_fsync == null ? '—' : v.appends_per_fsync.toFixed(1);
  return `<div class="admin-card">${title}
    ${row('Appends', fmt(v.appends), '', 'Records appended to the vector index WAL.')}
    ${row('Bytes Appended', fmtBytes(v.bytes_appended), '', 'Bytes appended to it, frames included.')}
    ${row('Fsyncs', fmt(v.fsyncs), '', 'Its fsyncs. The vector worker, partition maintenance and memtable flushes each sync once per batch; syncs that arrive together share one fsync.')}
    ${row('Flush Syncs', fmt(v.flush_syncs), '', 'Syncs a memtable flush asked for before writing its L0 files, because its namespace had records not yet durable in this log (so an L0 file never holds a write the log could lose). Usually far fewer than Fsyncs.')}
    ${row('Appends per Fsync', apf, '', 'Appends / Fsyncs: records made durable per fsync. Blank before the first fsync.')}
    ${row('GC Runs', fmt(v.gc_runs), '', 'Its GC passes: WAL GC ticks that found a segment wholly below the retired cut to delete.')}
    ${row('Segments Deleted', fmt(v.segments_deleted), '', 'Its segments deleted by GC.')}
    ${row('Pin Flushes', fmt(v.pin_flushes), '', 'Flushes of an idle namespace that held the retired cut back.')}
    ${row('Records Replayed', fmt(v.records_replayed), '', 'Records replayed into memtables when the server started.')}
    ${row('Records Skipped', fmt(v.records_skipped), '', 'Records skipped when the server started because their namespace had been dropped.')}
  </div>`;
}

// Field-index write buffers (engine-wide `index_overlay`). Every field index
// keeps the bitmap containers changed since the last index checkpoint in
// memory; one budget covers all of them. Past the soft limit the server asks
// for an early checkpoint; past the hard limit the writer that crossed it writes
// its own field out before returning (two fsyncs, so that write is slow). The
// limits are the server's `thresholds.index_overlay_soft_bytes` /
// `index_overlay_hard_bytes` settings.
function renderIndexWriteBufferCard(o, row) {
  if (!o) return '';
  const used = o.used_bytes ?? 0, peak = o.peak_bytes ?? 0;
  const soft = o.soft_limit_bytes ?? 0, hard = o.hard_limit_bytes ?? 0;
  const ratio = hard > 0 ? peak / hard : 0;
  const peakCls = peak > hard ? 'bad' : peak >= soft ? 'warn' : 'good';
  const spills = o.hard_spills ?? 0;
  const avgUs = spills > 0 ? (o.hard_spill_micros ?? 0) / spills : null;
  const avgSpill = avgUs == null ? '—'
    : avgUs < 1000 ? `${Math.round(avgUs)} µs`
    : avgUs < 10000 ? `${(avgUs / 1000).toFixed(1)} ms`
    : fmtMillis(Math.round(avgUs / 1000));
  return `<div class="admin-card">
        <div class="admin-card-title" title="Memory the field indexes hold for changes not yet written to their files, shared by every field of the database. In-memory counters, reset on restart.">FIELD-INDEX WRITE BUFFER</div>
        <div style="margin:6px 0 10px">
          <div class="progress-wrap" style="height:10px">
            <div class="progress-bar" style="width:${Math.min(ratio * 100, 100)}%;
                 background:${peak > hard ? 'var(--error)' : peak >= soft ? 'var(--warning)' : 'var(--success)'}"></div>
          </div>
          <div class="progress-label">peak ${fmtBytes(peak)} of ${fmtBytes(hard)} hard limit</div>
        </div>
        ${row('Used Now', fmtBytes(used), '', 'Bytes the write buffers hold now: changes made since the last index checkpoint, across every field.')}
        ${row('Peak', fmtBytes(peak), peakCls, 'Highest use since startup. Compare with the soft limit: a peak near it means early checkpoints are firing; raise the limits if the server has the memory.')}
        ${row('Soft Limit', fmtBytes(soft), '', 'thresholds.index_overlay_soft_bytes — crossing it requests an index checkpoint now.')}
        ${row('Hard Limit', fmtBytes(hard), '', 'thresholds.index_overlay_hard_bytes — a write that leaves use above it writes its own field out before returning.')}
        ${row('Soft Crossings', fmt(o.soft_crossings), (o.soft_crossings ?? 0) > 0 ? 'warn' : '', 'Times use rose past the soft limit, each asking for an early checkpoint. A steady climb means the write rate fills the buffers within one checkpoint interval.')}
        ${row('Hard-limit Spills', fmt(spills), spills > 0 ? 'bad' : 'good', 'Writes that found use over the hard limit and wrote their field out themselves (two fsyncs each). Should stay at 0; a steady rate means the limits are too small for the write rate.')}
        ${row('Avg Spill Time', avgSpill, '', 'Average time a hard-limit spill added to the write that triggered it.')}
      </div>`;
}

function fmtMillis(ms) {
  if (ms == null) return '—';
  if (ms < 1000)        return `${fmt(ms)} ms`;
  if (ms < 60000)       return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.floor(ms / 60000)}m ${Math.round((ms % 60000) / 1000)}s`;
}

// GC write amplification: bytes rewritten per byte reclaimed. Null until GC has
// reclaimed anything, so it stays blank rather than reading as a healthy 0×.
function fmtWriteAmp(x) {
  return x == null ? '—' : `${x.toFixed(2)}×`;
}

// At 1× GC rewrites as much as it frees — it is treading water. Flag before that.
function writeAmpClass(x) {
  if (x == null) return '';
  return x >= 1 ? 'bad' : x >= 0.5 ? 'warn' : 'good';
}

// A log's segment files as an expandable list, like value-log shards: `rowFn`
// renders one segment's row, `id` names the collapsible panel.
function renderSegmentList(id, title, segments, rowFn) {
  segments = segments ?? [];
  if (!segments.length) return '';
  return `
    <div style="margin-top:8px">
      <div class="vlog-shard-head" onclick="toggleVlogShard('${id}', this)" title="${esc(title)}">
        <span class="vlog-caret">▸</span>
        <span class="stat-key">Segments</span>
        <span class="stat-val">${fmt(segments.length)} file${segments.length === 1 ? '' : 's'}</span>
      </div>
      <div class="vlog-seg-list" id="${id}" style="display:none">${segments.map(rowFn).join('')}</div>
    </div>`;
}

// The WAL is a sequence of segment files, oldest first. A segment wholly below
// the cut is retired: every entry in it is in an SSTable, nothing in it is
// replayed, and WAL GC deletes it (unless a field index still needs it). Each
// file is created at its full size, so its size says nothing about what it holds.
function renderWalSegments(segments) {
  return renderSegmentList('wal-segs', 'Every WAL segment file on disk, oldest first.', segments, s => {
    const pc = s.pending_bytes > 0 ? 'warn' : 'good';
    return `
      <div class="vlog-seg" title="A ${fmtBytes(s.bytes)} file. ${s.retired ? 'Wholly below the cut: retired, WAL GC may delete it.' : `${fmtBytes(s.pending_bytes)} of entries in it would be replayed on the next open.`}">
        <span class="vlog-seg-id">seg ${fmt(s.segment_id)}</span>
        <span class="stat-val ${s.retired ? 'good' : ''}">${s.retired ? 'retired' : 'live'}</span>
        <span class="stat-val ${pc}">${fmtBytes(s.pending_bytes)} to replay</span>
      </div>`;
  });
}

// A position in either log (main WAL or vector index WAL): the segment file and
// the byte in it. The stats endpoints send `{segment_id, byte}`; field-index
// checkpoints and gap records send the raw position, `(segment_id << 32) | byte`.
function fmtLogPos(p) {
  if (p == null) return '—';
  if (typeof p === 'number') {
    const seg = Math.floor(p / 4294967296);
    return `seg ${fmt(seg)} @ ${fmt(p - seg * 4294967296)}`;
  }
  return `seg ${fmt(p.segment_id)} @ ${fmt(p.byte)}`;
}

// The vector index WAL (`GET /admin/storage/vector-index-wal`): one log per
// database where the vector worker writes its codes and partition maintenance
// its per-document writes. Segments are created at their full size, so a
// segment's file size says nothing about what it holds. A record is retired once
// the memtable holding its write is flushed; restart replays only records at or
// above the retired cut, and GC deletes segments wholly below it. Namespaces
// holding the cut have records no flush has covered yet; the WAL GC tick
// flushes them. Null (older server) hides the card.
function renderVectorIndexWalCard(v) {
  if (!v) return '';
  const cutSeg = v.retired_cut?.segment_id ?? 0;
  const holding = v.holding_cut ?? [];
  const holdingHtml = holding.length
    ? holding.map(h => `<span title="Replay for this namespace starts at ${esc(fmtLogPos(h.safe_offset))}">${esc(h.namespace)}</span>`).join(', ')
    : '—';
  const segs = renderSegmentList('vwal-segs', 'Every vector index WAL segment file, oldest first.', v.segments, s => {
    const retired = s.segment_id < cutSeg;
    return `
      <div class="vlog-seg" title="${retired ? 'Wholly below the retired cut: GC will delete it.' : 'Holds records at or above the retired cut: a restart would replay them.'}">
        <span class="vlog-seg-id">seg ${fmt(s.segment_id)}</span>
        <span class="stat-val ${retired ? 'good' : ''}">${retired ? 'retired, GC will delete' : 'live'}</span>
      </div>`;
  });
  return `
        <div class="admin-card">
          <div class="admin-card-title" title="The log the vector worker writes its chunk and whole-document codes to, and partition maintenance its per-document writes; one sync per batch makes them durable. One log per database. Read from on-disk state — survives restart.">VECTOR INDEX WAL</div>
          ${'stopped' in v ? `
          <div class="stat-row"><span class="stat-key" title="${esc(v.stopped
            ? `An fsync of the log failed: ${v.stopped}. The log refuses appends and syncs until the server restarts, so vector indexing has stopped (documents stay queued).`
            : 'The log accepts writes. It stops after a failed fsync, until the server restarts.')}">Status</span>
            <span class="stat-val ${v.stopped ? 'bad' : 'good'}">${v.stopped ? 'stopped — restart needed' : 'ok'}</span></div>` : ''}
          <div class="stat-row"><span class="stat-key" title="Segment files of the vector index WAL.">Segment Files</span>
            <span class="stat-val">${fmt(v.segment_count)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Total size of those segment files. Each is created at its full size (64 MiB), whatever it holds.">On-disk</span>
            <span class="stat-val">${fmtBytes(v.disk_bytes)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Bytes of records at or above the retired cut (segment headers and end markers excluded): what a restart would replay.">Unretired</span>
            <span class="stat-val">${fmtBytes(v.unretired_bytes)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Records below the retired cut are in SSTables; the tail is where the next record goes.">Retired Cut → Tail</span>
            <span class="stat-val" style="font-size:11px">${fmtLogPos(v.retired_cut)} → ${fmtLogPos(v.tail)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Everything below it is fsynced.">Durable Tail</span>
            <span class="stat-val" style="font-size:11px">${fmtLogPos(v.durable_tail)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Highest write sequence of a record appended since the server started, or found then at or above the retired cut.">Last Sequence</span>
            <span class="stat-val">${fmt(v.last_sequence)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Namespaces with records no flush has covered yet, so the retired cut cannot pass them. The WAL GC tick flushes them (sealing even an empty memtable), which releases them. Hover a name for where its replay starts.">Holding Cut</span>
            <span class="stat-val" style="font-size:12px">${holdingHtml}</span></div>
          ${segs}
        </div>`;
}

async function loadStorageStats() {
  const area = document.getElementById('admin-storage-stats');
  if (!area) return;
  try {
    const [h, s, w, sys, lsmArr, vlogArr, vwal] = await Promise.all([
      Api.health(), Api.stats(), Api.wal(), Api.systemStores(), Api.lsm(),
      Api.valueLog().catch(() => null),
      Api.vectorIndexWal().catch(() => null),
    ]);
    state.adminStats = s; state.adminWal = w;
    state.adminLsm  = Object.fromEntries((lsmArr  ?? []).map(x => [x.namespace, x]));
    state.adminVlog = Object.fromEntries((vlogArr ?? []).map(x => [x.namespace, x]));
    state.adminSys  = sys;

    const rowCountResults = await Promise.allSettled(
      state.stores.map(ds => Api.storeRowCount(ds.namespace))
    );
    state.adminRowCounts = Object.fromEntries(
      state.stores.map((ds, i) => [
        ds.namespace,
        rowCountResults[i].status === 'fulfilled' ? rowCountResults[i].value?.count : null,
      ])
    );

    const wasteClass = s.waste_ratio_pct > 40 ? 'bad' : s.waste_ratio_pct > 20 ? 'warn' : 'good';
    const pendClass  = w.pending_bytes > 16 * 1024 * 1024 ? 'warn' : 'good';
    const walHolding = (w.namespaces_holding_cut ?? []).map(esc).join(', ') || '—';
    const walAhead   = (w.namespaces_ahead_of_cut ?? [])
      .map(n => `<span title="Replay for this namespace starts at ${esc(fmtLogPos(n.safe_offset))}">${esc(n.namespace)}</span>`).join(', ') || '—';
    const walSegs = w.segments ?? [];
    const walDisk = walSegs.reduce((sum, seg) => sum + (seg.bytes ?? 0), 0);

    area.innerHTML = `
      <div class="admin-grid">
        <div class="admin-card">
          <div class="admin-card-title">SERVER</div>
          <div class="stat-row"><span class="stat-key">Status</span>
            <span class="stat-val good">${esc(h.status)}</span></div>
          <div class="stat-row"><span class="stat-key">Uptime</span>
            <span class="stat-val">${fmtUptime(h.uptime_s)}</span></div>
          <div class="stat-row"><span class="stat-key">Base URL</span>
            <span class="stat-val" style="font-size:12px">${esc(state.baseUrl)}</span></div>
        </div>

        <div class="admin-card">
          <div class="admin-card-title" title="Value-log aggregate across every namespace, recomputed from on-disk state on every request — survives restart.">STORAGE STATS</div>
          <div class="stat-row"><span class="stat-key" title="Live (non-garbage) bytes in the value log.">Live Data</span>
            <span class="stat-val">${fmtBytes(s.live_bytes)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Reclaimable dead bytes across the value log (superseded or deleted records awaiting GC).">Garbage</span>
            <span class="stat-val ${wasteClass}">${fmtBytes(s.garbage_bytes)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Dead / total written. High = value-log GC is overdue.">Waste Ratio</span>
            <span class="stat-val ${wasteClass}">${s.waste_ratio_pct.toFixed(1)}%</span></div>
          ${s.segment_count != null ? `
          <div class="stat-row"><span class="stat-key" title="Value-log segment files on disk across every namespace.">Segment Files</span>
            <span class="stat-val">${fmt(s.segment_count)}${s.namespaces != null ? ` <span class="text-muted" style="font-size:11px">across ${fmt(s.namespaces)} ns</span>` : ''}</span></div>` : ''}
          ${s.disk_bytes != null ? `
          <div class="stat-row"><span class="stat-key" title="Bytes those segment files occupy on disk.">On-disk</span>
            <span class="stat-val">${fmtBytes(s.disk_bytes)}</span></div>` : ''}
          <div class="stat-row"><span class="stat-key" title="Value-log GC passes ever run (persisted in metadata).">GC Runs</span>
            <span class="stat-val">${fmt(s.total_gc_runs)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Bytes ever reclaimed by value-log GC (persisted).">Bytes Reclaimed</span>
            <span class="stat-val">${fmtBytes(s.total_bytes_reclaimed)}</span></div>
        </div>

        <div class="admin-card">
          <div class="admin-card-title" title="The write-ahead log every WAL-backed write goes through: each returns once an fsync covers it. Read from on-disk state — survives restart.">WAL</div>
          ${'stopped' in w ? `
          <div class="stat-row"><span class="stat-key" title="${esc(w.stopped
            ? `An fsync of the WAL failed: ${w.stopped}. Every write is refused until the server restarts.`
            : 'The WAL accepts writes. It stops after a failed fsync, until the server restarts.')}">Status</span>
            <span class="stat-val ${w.stopped ? 'bad' : 'good'}">${w.stopped ? 'stopped — restart needed' : 'ok'}</span></div>` : ''}
          <div class="stat-row"><span class="stat-key" title="Segment files of the WAL.">Segment Files</span>
            <span class="stat-val">${fmt(walSegs.length)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Total size of those segment files. Each is created at its full size (${fmtBytes(w.segment_size)}), whatever it holds.">On-disk</span>
            <span class="stat-val">${fmtBytes(walDisk)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Bytes of entries from the cut to the tail (segment headers and end markers excluded): what a restart would replay. A large backlog hints at flush lag.">To Replay</span>
            <span class="stat-val ${pendClass}">${fmtBytes(w.pending_bytes)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Every entry below the cut is in an SSTable; the tail is where the next write goes.">Cut → Tail</span>
            <span class="stat-val" style="font-size:11px">${fmtLogPos(w.cut)} → ${fmtLogPos(w.tail)}</span></div>
          ${w.durable_tail ? `
          <div class="stat-row"><span class="stat-key" title="Everything below it is fsynced. Equal to the tail whenever no write is waiting for its fsync.">Durable Tail</span>
            <span class="stat-val" style="font-size:11px">${fmtLogPos(w.durable_tail)}</span></div>` : ''}
          <div class="stat-row"><span class="stat-key" title="The first entry still on disk; WAL GC deleted the segments below it.">Head</span>
            <span class="stat-val" style="font-size:11px">${fmtLogPos(w.head)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Namespaces with writes not yet in an SSTable; the slowest holds the cut. The WAL GC tick flushes them.">Holding Cut</span>
            <span class="stat-val" style="font-size:11px">${walHolding}</span></div>
          <div class="stat-row"><span class="stat-key" title="Namespaces whose writes are in SSTables past the cut: a restart skips their entries below their own position. Hover a name for it.">Ahead of Cut</span>
            <span class="stat-val" style="font-size:11px">${walAhead}</span></div>
          <div class="stat-row"><span class="stat-key" title="WAL GC passes ever run (persisted).">GC Runs</span>
            <span class="stat-val">${fmt(w.total_gc_runs)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Bytes of segment files ever deleted by WAL GC (persisted).">Bytes Reclaimed</span>
            <span class="stat-val">${fmtBytes(w.total_bytes_reclaimed)}</span></div>
          ${w.last_sequence != null ? `
          <div class="stat-row"><span class="stat-key" title="Highest write sequence handed out as of the last WAL metadata save (every flush and WAL GC pass saves it). A restart's sequence counter starts above it.">Last Sequence</span>
            <span class="stat-val">${fmt(w.last_sequence)}</span></div>` : ''}
          ${renderWalSegments(w.segments)}
        </div>
        ${renderVectorIndexWalCard(vwal)}
      </div>

      <div class="section">
        <div class="section-header"><span class="section-title">OVERALL WASTE RATIO</span></div>
        <div class="progress-wrap" style="height:12px">
          <div class="progress-bar" style="width:${Math.min(s.waste_ratio_pct,100)}%;
               background:${s.waste_ratio_pct>40?'var(--error)':s.waste_ratio_pct>20?'var(--warning)':'var(--success)'}">
          </div>
        </div>
        <div class="progress-label">${s.waste_ratio_pct.toFixed(1)}% garbage</div>
      </div>

      ${renderStorageNsSection()}
    `;
    renderStorageNsDetail();
  } catch (e) {
    area.innerHTML = `<div class="alert alert-error">Failed to load stats: ${esc(e.message)}</div>`;
  }
}

// ── Namespace section ───────────────────────────────────────────────────────────
// Storage detail for the store selected in the sidebar (a user store or a
// system namespace). Each entry carries a `kind` that decides which meta
// endpoint and renderer the detail uses.
function storageSelectedEntry() {
  const s = state.selectedStore;
  if (!s) return null;
  if (state.selectedStoreType === 'system') {
    return s.sysKind === 'doc'
      ? { key: `doc:${s.namespace}`, name: s.namespace, kind: 'sys-doc', store: s }
      : { key: `kv:${s.namespace}`,  name: s.namespace, kind: 'sys-kv',  store: s };
  }
  const kind = state.selectedStoreType === 'kv' ? 'kv' : 'doc';
  return { key: s.namespace, name: s.namespace, kind, store: s };
}

function renderStorageNsSection() {
  const entry = storageSelectedEntry();
  return `
    <div class="section">
      <div class="section-header">
        <span class="section-title">NAMESPACE${entry ? `: ${esc(entry.name.toUpperCase())}` : ''}</span>
      </div>
      <div id="storage-ns-detail">${entry ? '<div class="spinner"></div>'
        : '<div class="text-muted" style="padding:12px 0">Select a store in the sidebar (or a namespace under System) to see its storage detail.</div>'}</div>
    </div>
  `;
}

function renderStorageNsDetail() {
  const area = document.getElementById('storage-ns-detail');
  if (!area) return;
  const entry = storageSelectedEntry();
  if (!entry) return;
  const needsMeta = entry.kind !== 'sys-doc';
  area.innerHTML = `
    ${renderStorageEntrySummary(entry)}
    ${needsMeta ? '<div id="storage-ns-meta"><div class="spinner" style="margin:12px 0"></div></div>' : ''}
  `;
  if (needsMeta) loadStorageEntryMeta(entry);
}

// The summary header card for a selected namespace, mirroring the header row that
// used to appear in each per-category list.
function renderStorageEntrySummary(entry) {
  const { kind, store } = entry;
  const lsm = state.adminLsm?.[entry.name];
  const entryCount = lsm ? fmt(lsm.total_entries) : '—';
  const diskSize   = lsm ? fmtBytes(lsm.total_size_bytes) : '—';

  if (kind === 'doc') {
    const rowCount = state.adminRowCounts?.[entry.name];
    const nsEsc = esc(entry.name);
    return `
      <div class="sys-store-row">
        <div class="sys-store-header">
          <div class="sys-store-identity">
            <span class="sys-store-name">${nsEsc}</span>
            ${keyTypeBadge(store.key_type)}
            ${lsmCompactionBadge(lsm)}
          </div>
          <div class="sys-store-meta">
            <span class="stat-key">Rows</span>
            <span class="stat-val">${rowCount != null ? fmt(rowCount) : '—'}</span>
            <span class="stat-key" style="margin-left:12px">LSM Entries</span>
            <span class="stat-val">${entryCount}</span>
            <span class="stat-key" style="margin-left:12px">On-disk</span>
            <span class="stat-val">${diskSize}</span>
            <button class="btn btn-sm btn-ghost"
                    onclick="adminExportSchema('${nsEsc}')">⬇ Export</button>
          </div>
        </div>
      </div>`;
  }

  if (kind === 'kv') {
    return `
      <div class="sys-store-row">
        <div class="sys-store-header">
          <div class="sys-store-identity">
            <span class="sys-store-name">${esc(entry.name)}</span>
            <span class="badge badge-kv">KV</span>
            ${keyTypeBadge(store.key_type)}
            ${kvValueTypeBadge(store.value_type)}
            ${store.semantic_search_enabled
              ? '<span class="badge badge-indexed">✨ Semantic ON</span>' : ''}
            ${lsmCompactionBadge(lsm)}
          </div>
          <div class="sys-store-meta">
            ${store.ns_id != null
              ? `<span class="stat-key">NS ID</span>
                 <span class="stat-val" style="font-size:11px">#${store.ns_id}</span>` : ''}
            <span class="stat-key" style="margin-left:12px">LSM Entries</span>
            <span class="stat-val">${entryCount}</span>
            <span class="stat-key" style="margin-left:12px">On-disk</span>
            <span class="stat-val">${diskSize}</span>
          </div>
        </div>
      </div>`;
  }

  if (kind === 'sys-kv') {
    return `
      <div class="sys-store-row">
        <div class="sys-store-header">
          <div class="sys-store-identity">
            <span class="sys-store-name">${esc(store.name)}</span>
            <span class="badge badge-attr">KV</span>
            ${store.ttl_enabled
              ? `<span class="badge badge-indexed">TTL ${fmtDuration(store.ttl_secs)}</span>${store.ttl_max_deletes_per_run != null ? `<span class="badge badge-attr">max ${fmt(store.ttl_max_deletes_per_run)}/run</span>` : ''}`
              : ''}
            <span class="sys-store-purpose">${esc(store.purpose)}</span>
          </div>
          <div class="sys-store-meta">
            <span class="stat-key">NS ID</span>
            <span class="stat-val" style="font-size:11px">#${store.ns_id}</span>
            <span class="stat-key" style="margin-left:12px">LSM Entries</span>
            <span class="stat-val">${fmt(store.lsm_entry_count)}</span>
          </div>
        </div>
      </div>`;
  }

  // sys-doc — no per-store meta endpoint, so the summary is the whole view
  return `
    <div class="sys-store-row">
      <div class="sys-store-header">
        <div class="sys-store-identity">
          <span class="sys-store-name">${esc(store.namespace)}</span>
          <span class="badge badge-uuid">Doc</span>
          ${store.semantic_search_enabled
            ? '<span class="badge badge-indexed">✨ Semantic ON</span>' : ''}
        </div>
        <div class="sys-store-meta">
          <span class="stat-key">NS ID</span>
          <span class="stat-val" style="font-size:11px">#${store.ns_id}</span>
        </div>
      </div>
    </div>
    <div class="alert alert-info" style="margin-top:8px">
      This system doc store exposes no per-namespace storage metrics.
    </div>`;
}

// Load and render the LSM/value-log detail for the selected namespace into
// #storage-ns-meta. Dispatches endpoint + renderer by kind.
async function loadStorageEntryMeta(entry) {
  const meta = document.getElementById('storage-ns-meta');
  if (!meta) return;
  try {
    let m, html;
    if (entry.kind === 'sys-kv') {
      m = await Api.systemStoreMeta(entry.name);
      graftStorageMeta(m);
      html = renderSystemStoreMeta(m);
    } else {
      m = await Api.storeKvMeta(entry.name);
      graftStorageMeta(m);
      html = entry.kind === 'doc' ? renderDocStoreKvMeta(m) : renderSystemStoreMeta(m);
    }
    // Guard against a race where the selection changed while the request was in flight.
    if (document.getElementById('storage-ns-meta') !== meta) return;
    meta.innerHTML = html;
  } catch (e) {
    if (e.message.includes('404') || e.message.toLowerCase().includes('not been opened')) {
      meta.innerHTML = `
        <div class="alert alert-info" style="margin-top:8px">
          This store has not been opened yet — it is created on first use
          (e.g. after the first semantic-search query).
        </div>`;
    } else {
      meta.innerHTML = `<div class="alert alert-error" style="margin-top:8px">${esc(e.message)}</div>`;
    }
  }
}

// ── Field-index waste ───────────────────────────────────────────────────────────
// Per-field reclaimable dead space in the field-index bitmap/keymap stores.
// Use it to decide whether to force a Field Index Checkpoint.
function renderIndexWasteSection(waste) {
  if (!waste) return '';
  const namespaces = (waste.namespaces ?? []).filter(n => (n.fields ?? []).length);
  const threshold  = waste.threshold ?? 0;
  const thresholdPct = (threshold * 100).toFixed(0);

  const overCount = namespaces.reduce(
    (acc, n) => acc + n.fields.filter(f => f.over_threshold).length, 0);

  const wasteCell = (ratio) => {
    if (ratio == null) return '<span class="stat-val text-muted">—</span>';
    const pct = ratio * 100;
    const cls = ratio >= threshold ? 'bad' : pct >= threshold * 50 ? 'warn' : 'good';
    return `<span class="stat-val ${cls}">${pct.toFixed(1)}%</span>`;
  };

  const nsBlocks = namespaces.map(n => {
    const fieldRows = n.fields.map(f => `
      <div class="stat-row index-waste-row${f.over_threshold ? ' over-threshold' : ''}">
        <span class="stat-key">
          ${esc(f.field_name)}
          <span class="badge badge-attr">${esc(f.field_type)}</span>
          ${f.over_threshold ? '<span class="badge badge-error">over threshold</span>' : ''}
        </span>
        <span class="sys-store-meta">
          <span class="stat-key" title="Reclaimable fraction of the bitmap store. Each index checkpoint appends the bitmap containers that changed and a new directory per changed value, leaving the old copies behind. Grows with write churn; compaction reclaims it.">bitmap</span> ${wasteCell(f.bitmap_waste_ratio)}
          <span class="stat-key" style="margin-left:12px" title="Reclaimable fraction of the keymap blob store (slot → value). Grows under distinct-value churn.">keymap</span> ${wasteCell(f.keymap_waste_ratio)}
          ${f.distinct_count != null
            ? `<span class="stat-key" style="margin-left:12px" title="Distinct indexed values for this field.">distinct</span>
               <span class="stat-val">${fmt(f.distinct_count)}</span>` : ''}
        </span>
      </div>`).join('');
    return `
      <div class="sys-store-row">
        <div class="sys-store-header">
          <div class="sys-store-identity">
            <span class="sys-store-name">${esc(n.namespace)}</span>
            <span class="stat-key">NS ID</span>
            <span class="stat-val" style="font-size:11px">#${n.ns_id}</span>
          </div>
        </div>
        <div style="padding:4px 0 8px">${fieldRows}</div>
      </div>`;
  }).join('');

  return `
    <div class="section">
      <div class="section-header">
        <span class="section-title">FIELD INDEX WASTE</span>
        <span class="text-muted" style="font-size:12px">
          fleet-wide ratios · compaction threshold ${thresholdPct}%${overCount
            ? ` · <span class="stat-val bad">${overCount} field${overCount !== 1 ? 's' : ''} over threshold</span> — run Field Index Checkpoint`
            : ' · all fields healthy'} · per-field byte detail in Field Index Operations → Blob Stats
        </span>
      </div>
      <div class="sys-stores-list">
        ${namespaces.length
          ? nsBlocks
          : '<div class="text-muted" style="padding:12px 0">No indexed fields found</div>'}
      </div>
    </div>
  `;
}

// The per-store kv-meta endpoints omit data that only the engine-wide listings
// carry: the live in-memory LSM block (/admin/storage/lsm) and value-log physical
// st_blocks bytes (/admin/storage/value-log). Graft those onto a kv-meta payload
// from the snapshots cached in state during loadStorageStats so the Monitor card
// shows the full picture. No-op when a snapshot is missing.
function graftVlogPhysical(vlog) {
  if (!vlog) return;
  const src = state.adminVlog?.[vlog.namespace];
  if (!src) return;
  if (src.total_physical_bytes != null) vlog.total_physical_bytes = src.total_physical_bytes;
  const byBucket = Object.fromEntries((src.shards ?? []).map(s => [s.bucket, s]));
  for (const sh of vlog.shards ?? []) {
    const ss = byBucket[sh.bucket];
    if (ss) { sh.physical_bytes = ss.physical_bytes; sh.logical_bytes = ss.logical_bytes; }
  }
}

function graftLsmInMemory(lsm) {
  if (lsm) lsm.in_memory = state.adminLsm?.[lsm.namespace]?.in_memory ?? null;
}

function graftStorageMeta(m) {
  if (!m) return;
  graftLsmInMemory(m.lsm);
  graftVlogPhysical(m.value_log);
  for (const a of m.associated_stores ?? []) {
    graftLsmInMemory(a.lsm);
    graftVlogPhysical(a.value_log);
  }
}

// Inline LSM in-memory badge for compact store-row headers (active compaction).
function lsmCompactionBadge(lsm) {
  return lsm?.in_memory?.compaction_in_progress
    ? '<span class="badge badge-indexed">⚙ compacting</span>' : '';
}

// Unique DOM id per LSM card so the per-level shard tabs of multiple cards on the
// same page (system store + companion stores, etc.) don't collide.
let lsmCardSeq = 0;

// Switch the active level tab inside a single LSM card. Scoped by data-lsm-card so
// other LSM cards' tabs are untouched.
function switchLsmLevel(cardId, idx) {
  document.querySelectorAll(`.lsm-lvl-tab[data-lsm-card="${cardId}"]`).forEach(b =>
    b.classList.toggle('active', Number(b.dataset.lsmIdx) === idx));
  document.querySelectorAll(`.lsm-lvl-panel[data-lsm-card="${cardId}"]`).forEach(p =>
    p.classList.toggle('active', Number(p.dataset.lsmIdx) === idx));
}

function renderLsmCard(lsm) {
  if (!lsm) return `
    <div class="admin-card" style="flex:1">
      <div class="admin-card-title">LSM</div>
      <div class="text-muted">No SST files written yet</div>
    </div>`;

  const im = lsm.in_memory;
  const inMemoryHtml = im ? `
    <div class="admin-card-title" style="margin-top:10px;margin-bottom:4px">
      IN-MEMORY ${im.compaction_in_progress ? '<span class="badge badge-indexed">⚙ compacting</span>' : ''}
    </div>
    <div class="stat-row"><span class="stat-key">Memtable Entries</span>
      <span class="stat-val">${fmt(im.memtable_entries)}</span></div>
    <div class="stat-row"><span class="stat-key">Sealed Entries</span>
      <span class="stat-val">${fmt(im.read_only_entries)}</span></div>
    <div class="stat-row"><span class="stat-key">Sealed Memtables</span>
      <span class="stat-val ${im.read_only_count > 0 ? 'warn' : ''}">${fmt(im.read_only_count)}</span></div>
  ` : '';

  return `
    <div class="admin-card" style="flex:1">
      <div class="admin-card-title">LSM</div>
      <div class="stat-row"><span class="stat-key">Total Entries</span>
        <span class="stat-val">${fmt(lsm.total_entries)}</span></div>
      <div class="stat-row"><span class="stat-key">On-disk Size</span>
        <span class="stat-val">${fmtBytes(lsm.total_size_bytes)}</span></div>
      <div class="stat-row"><span class="stat-key">Levels</span>
        <span class="stat-val">${lsm.level_count}</span></div>
      <div class="stat-row"><span class="stat-key">Manifest Version</span>
        <span class="stat-val">${lsm.manifest_version}</span></div>
      <div class="stat-row"><span class="stat-key">Created</span>
        <span class="stat-val" style="font-size:11px">${new Date(lsm.created_at_ms).toLocaleString()}</span></div>
      ${inMemoryHtml}
      ${renderLsmLevelTabs(lsm.levels)}
    </div>`;
}

// Per-level (L0 / L1 / …) shard breakdown. Each level's buckets are the SSTable
// shards the manifest tracks; the /admin/storage LSM payload carries them but the
// summary card used to drop everything below the level aggregate. Stacked as tabs
// so a wide bucket count doesn't blow up the card height.
function renderLsmLevelTabs(levels) {
  levels = levels ?? [];
  if (!levels.length) return '';
  const cardId = `lsm-card-${++lsmCardSeq}`;

  const tabs = levels.map((lvl, i) => `
    <button class="lsm-lvl-tab ${i === 0 ? 'active' : ''}"
            data-lsm-card="${cardId}" data-lsm-idx="${i}"
            onclick="switchLsmLevel('${cardId}', ${i})"
            title="${lvl.bucket_count} shard(s), ${fmt(lvl.total_entries)} entries">L${lvl.level} · ${lvl.bucket_count}</button>
  `).join('');

  const panels = levels.map((lvl, i) => {
    const buckets = lvl.buckets ?? [];
    const rows = buckets.length ? buckets.map(b => {
      const files = b.files ?? [];
      const size = files.reduce((a, f) => a + (f.size_bytes || 0), 0);
      const fc = b.file_count ?? files.length;
      return `
        <div class="stat-row" title="${fc} SSTable file(s), ${fmtBytes(size)} on disk">
          <span class="stat-key">Shard ${b.bucket}</span>
          <span class="stat-val">${fmt(b.total_entries)} entries</span>
          <span class="stat-val" style="margin-left:8px">${fmtBytes(size)}</span>
          <span class="stat-val text-muted" style="margin-left:8px;font-size:11px">${fc} file${fc === 1 ? '' : 's'}</span>
        </div>`;
    }).join('') : '<div class="text-muted" style="font-size:11px;padding:4px 0">No shards at this level</div>';
    return `
      <div class="lsm-lvl-panel ${i === 0 ? 'active' : ''}" data-lsm-card="${cardId}" data-lsm-idx="${i}">
        ${rows}
      </div>`;
  }).join('');

  return `
    <div class="admin-card-title" style="margin-top:10px;margin-bottom:6px">SHARDS BY LEVEL</div>
    <div class="lsm-lvl-tabs">${tabs}</div>
    ${panels}`;
}

function renderVlogCard(vlog) {
  if (!vlog) return `
    <div class="admin-card" style="flex:1">
      <div class="admin-card-title">VALUE LOG</div>
      <div class="text-muted">No data written yet</div>
    </div>`;

  const wc = vlog.waste_ratio_pct > 40 ? 'bad' : vlog.waste_ratio_pct > 20 ? 'warn' : 'good';
  return `
    <div class="admin-card" style="flex:1">
      <div class="admin-card-title">VALUE LOG</div>
      <div class="stat-row"><span class="stat-key">Live Data</span>
        <span class="stat-val">${fmtBytes(vlog.total_live_bytes)}</span></div>
      <div class="stat-row"><span class="stat-key">Garbage</span>
        <span class="stat-val ${wc}">${fmtBytes(vlog.total_garbage_bytes)}</span></div>
      <div class="stat-row"><span class="stat-key">Waste Ratio</span>
        <span class="stat-val ${wc}">${vlog.waste_ratio_pct.toFixed(1)}%</span></div>
      ${vlog.total_physical_bytes != null ? `
      <div class="stat-row"><span class="stat-key" title="Blocks actually allocated on disk (st_blocks); sparse GC holes excluded">On-disk (physical)</span>
        <span class="stat-val">${fmtBytes(vlog.total_physical_bytes)}</span></div>` : ''}
      <div style="margin:8px 0 4px">
        <div class="progress-wrap">
          <div class="progress-bar" style="width:${Math.min(vlog.waste_ratio_pct,100)}%;
               background:${vlog.waste_ratio_pct>40?'var(--error)':vlog.waste_ratio_pct>20?'var(--warning)':'var(--success)'}">
          </div>
        </div>
      </div>
      ${renderVlogShards(vlog.shards)}
    </div>`;
}

// Unique DOM id per value-log card, so the per-shard segment panels of several
// cards on one page (store + its companion stores) don't collide.
let vlogCardSeq = 0;

// Shards, each expandable into the segment files it holds. A sharded value log is
// now n append-only segment files per shard: exactly one unsealed active tail
// (never collected) plus sealed segments, which are what GC selects from. The
// segment rows are what make an imminent GC legible — a sealed segment at 100%
// garbage is a file about to be unlinked whole.
function renderVlogShards(shards) {
  shards = shards ?? [];
  if (!shards.length) return '';
  const cardId = `vlog-card-${++vlogCardSeq}`;

  const rows = shards.map((sh, i) => {
    const sc = sh.waste_ratio_pct > 40 ? 'bad' : sh.waste_ratio_pct > 20 ? 'warn' : 'good';
    const panelId = `${cardId}-shard-${i}`;
    const segs = sh.segments ?? [];
    // segment_count is authoritative; segments[] is the breakdown of the same files.
    const n = sh.segment_count ?? segs.length;
    const sealed = sh.sealed_segment_count;

    const phys = sh.physical_bytes != null
      ? `<span class="stat-val text-muted" style="margin-left:8px;font-size:11px"
               title="Bytes the shard's segment files occupy on disk${sh.logical_bytes != null ? ` (${fmtBytes(sh.logical_bytes)} of tracked record bytes)` : ''}">${fmtBytes(sh.physical_bytes)} on disk</span>`
      : '';

    const meta = [
      `${n} seg${n === 1 ? '' : 's'}`,
      sealed != null ? `${sealed} sealed` : null,
      sh.active_segment_id != null ? `active #${sh.active_segment_id}` : null,
      sh.next_segment_id != null ? `next #${sh.next_segment_id}` : null,
    ].filter(Boolean).join(' · ');

    return `
      <div class="vlog-shard">
        <div class="vlog-shard-head" onclick="toggleVlogShard('${panelId}', this)"
             title="Click to list this shard's segment files.${sh.next_segment_id != null
               ? ` Segment ids are never reused, so next #${sh.next_segment_id} also counts every segment this shard has ever created.` : ''}">
          <span class="vlog-caret">▸</span>
          <span class="stat-key">Shard ${sh.bucket}</span>
          <span class="stat-val">${fmtBytes(sh.live_bytes)} live</span>
          <span class="stat-val ${sc}" style="margin-left:8px">${sh.waste_ratio_pct.toFixed(1)}% waste</span>
          ${phys}
        </div>
        <div class="vlog-shard-meta">${esc(meta)}</div>
        <div class="vlog-seg-list" id="${panelId}" style="display:none">
          ${renderVlogSegmentRows(segs)}
        </div>
      </div>`;
  }).join('');

  return `
    <div class="admin-card-title" style="margin-top:10px;margin-bottom:4px">SHARDS (${shards.length})</div>
    ${rows}`;
}

function renderVlogSegmentRows(segs) {
  if (!segs.length) {
    return '<div class="text-muted" style="font-size:11px;padding:4px 0">No segment files yet</div>';
  }
  return segs.map(s => {
    const gc = s.garbage_ratio_pct > 40 ? 'bad' : s.garbage_ratio_pct > 20 ? 'warn' : 'good';
    // The active tail is still being appended to and is never a GC target, so it is
    // called out even when its garbage ratio looks alarming.
    const tag = s.sealed
      ? '<span class="badge badge-attr" title="Immutable — GC selects from these">sealed</span>'
      : '<span class="badge badge-indexed" title="The active tail: still being appended to, never collected">active</span>';
    return `
      <div class="vlog-seg" title="File ${fmtBytes(s.file_bytes)} (16-byte header + records) · ${fmtBytes(s.total_bytes)} of records, ${fmtBytes(s.live_bytes)} live / ${fmtBytes(s.garbage_bytes)} garbage">
        <span class="vlog-seg-id">seg ${s.segment_id}</span>
        <span class="vlog-seg-file">${fmtBytes(s.file_bytes)}</span>
        <span class="stat-val">${fmtBytes(s.live_bytes)} live</span>
        <span class="stat-val ${gc}">${s.garbage_ratio_pct.toFixed(0)}% garbage</span>
        <span class="vlog-seg-bar">
          <span class="progress-wrap" style="height:4px">
            <span class="progress-bar" style="display:block;height:100%;width:${Math.min(s.garbage_ratio_pct, 100)}%;
                  background:${s.garbage_ratio_pct > 40 ? 'var(--error)' : s.garbage_ratio_pct > 20 ? 'var(--warning)' : 'var(--success)'}"></span>
          </span>
        </span>
        ${tag}
      </div>`;
  }).join('');
}

function toggleVlogShard(panelId, head) {
  const panel = document.getElementById(panelId);
  if (!panel) return;
  const open = panel.style.display !== 'none';
  panel.style.display = open ? 'none' : 'block';
  const caret = head?.querySelector('.vlog-caret');
  if (caret) caret.textContent = open ? '▸' : '▾';
}

function renderTtlCard(m) {
  return `
    <div class="admin-card" style="flex:1">
      <div class="admin-card-title">TTL CONFIGURATION</div>
      <div class="stat-row"><span class="stat-key">TTL Period</span>
        <span class="stat-val">${fmtDuration(m.ttl_secs)}</span></div>
      ${m.ttl_max_deletes_per_run != null
        ? `<div class="stat-row"><span class="stat-key">Max Deletes / Run</span>
           <span class="stat-val">${fmt(m.ttl_max_deletes_per_run)}</span></div>`
        : ''}
    </div>`;
}

function renderSystemStoreMeta(m) {
  return `
    <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:10px;padding-top:10px;
                border-top:1px solid var(--border)">
      ${m.ttl_enabled ? renderTtlCard(m) : ''}
      ${renderLsmCard(m.lsm)}
      ${renderVlogCard(m.value_log)}
    </div>`;
}

function renderDocStoreKvMeta(m) {
  const companionHtml = (m.associated_stores ?? []).length === 0 ? '' : `
    <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border)">
      <div class="admin-card-title" style="margin-bottom:10px">
        COMPANION STORES (${m.associated_stores.length})
      </div>
      ${m.associated_stores.map(s => `
        <div style="margin-bottom:14px">
          <div style="display:flex;align-items:baseline;gap:8px;margin-bottom:6px">
            <span class="sys-store-name">${esc(s.name)}</span>
            <span class="text-muted" style="font-size:11px">${esc(s.purpose)}</span>
          </div>
          <div style="display:flex;gap:12px;flex-wrap:wrap">
            ${renderLsmCard(s.lsm)}
            ${renderVlogCard(s.value_log)}
          </div>
        </div>
      `).join('')}
    </div>`;

  return `
    <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border)">
      <div style="display:flex;gap:12px;flex-wrap:wrap">
        ${renderLsmCard(m.lsm)}
        ${renderVlogCard(m.value_log)}
      </div>
      ${companionHtml}
    </div>`;
}

function fmtDuration(secs) {
  if (!secs) return '';
  if (secs < 3600) return `${secs}s`;
  if (secs < 86400) return `${(secs / 3600).toFixed(0)}h`;
  return `${(secs / 86400).toFixed(0)}d`;
}

async function adminRefresh() {
  await loadStorageStats();
  toast('Stats refreshed');
}

async function adminTriggerGc() {
  const el = document.getElementById('admin-action-result');
  if (!el) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const r = await Api.triggerGc();
    el.innerHTML = `<div class="alert alert-success">
      GC complete — ${r.namespaces_collected} namespace(s) collected.
      ${r.results.map(x => `<br>${esc(x.namespace)}: ${fmtBytes(x.bytes_reclaimed)} reclaimed`
        + `${x.gc_duration_ms != null ? ` in ${fmtMillis(x.gc_duration_ms)}` : ''}`
        + `${x.bytes_live != null ? ` · ${fmtBytes(x.bytes_live)} live` : ''}`).join('')}
    </div>`;
    toast('GC complete');
    loadStorageStats();
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function adminTriggerWalGc() {
  const el = document.getElementById('admin-action-result');
  if (!el) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const r = await Api.triggerWalGc();
    el.innerHTML = `<div class="alert alert-success">
      WAL GC complete — reclaimed ${fmtBytes(r.bytes_reclaimed)};
      ${fmtBytes(r.pending_bytes)} of WAL still to replay on recovery
    </div>`;
    toast('WAL GC complete');
    loadStorageStats();
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function adminCompact() {
  const el = document.getElementById('admin-action-result');
  if (!el) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    await Api.compact();
    el.innerHTML = '<div class="alert alert-success">LSM compaction complete</div>';
    toast('Compaction complete');
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function adminIndexCheckpoint(btn) {
  const el = document.getElementById('admin-action-result');
  if (!el) return;
  if (btn) btn.disabled = true;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    await Api.indexCheckpoint();
    const msg = 'Field index checkpoint started — the flush and compaction run in the background. '
      + 'Check the server log file for progress and the checkpointed field count.';
    el.innerHTML = `<div class="alert alert-success">${msg}</div>`;
    toast('Field index checkpoint started — see log for progress');
    loadStorageStats();
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
    toast(`Field index checkpoint failed: ${e.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** Ask first: clearing cannot be undone and empties what recall checks sample. */
async function adminClearQueryCache() {
  const sys = await Api.systemStores().catch(() => null);
  const n = sys?.kv_stores?.find(k => k.name === 'system_qemb_cache')?.lsm_entry_count;
  openModal(`
    <div class="modal-title">Clear the query-embedding cache?</div>
    <p style="line-height:1.6;margin:0 0 10px">
      This deletes ${n != null ? `all <strong>${fmt(n)}</strong> cached ${n === 1 ? 'entry' : 'entries'}` : 'every cached entry'},
      for every semantic-search store. It cannot be undone.
    </p>
    <ul class="text-muted" style="line-height:1.6;margin:0 0 12px 18px">
      <li>Each query is embedded again the next time it is searched, so the first searches are slower.</li>
      <li>Recall checks sample real queries from this cache: they have fewer to sample until it refills.</li>
    </ul>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" onclick="closeModal(); doClearQueryCache()">🗑 Clear Cache</button>
    </div>`);
}

async function doClearQueryCache() {
  const el = document.getElementById('admin-action-result');
  if (!el) return;
  el.innerHTML = '<div class="spinner"></div>';
  try {
    const result = await Api.clearQueryEmbeddingCache();
    const cleared = result?.cleared ?? 0;
    el.innerHTML = `<div class="alert alert-success">Query embedding cache cleared — ${fmt(cleared)} entr${cleared === 1 ? 'y' : 'ies'} removed</div>`;
    toast(`Query cache cleared (${fmt(cleared)} entries)`);
  } catch (e) {
    el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
    toast(`Clear cache failed: ${e.message}`, 'error');
  }
}

async function adminExportSchema(ns) {
  try {
    const blob = await Api.exportSchema(ns);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${ns}-schema.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(a.href);
    toast(`Schema for '${ns}' downloaded`);
  } catch (e) {
    toast(`Export failed: ${e.message}`, 'error');
  }
}

function adminImportSchema() {
  const input = document.getElementById('admin-import-file');
  if (input) { input.value = ''; input.click(); }
}

async function adminImportSchemaFile(input) {
  const file = input.files[0];
  if (!file) return;
  const el = document.getElementById('admin-import-result');
  if (el) el.innerHTML = '<div class="spinner"></div>';
  try {
    const text = await file.text();
    let schema;
    try { schema = JSON.parse(text); } catch { throw new Error('Invalid JSON file'); }
    // The unified import endpoint dispatches on the schema's `store_type`.
    const isKv = schema.store_type === 'kv' || (schema.store_type == null && schema.value_type != null);
    await Api.importStoreSchema(schema);
    const storeKind = isKv ? 'KV store' : 'store';
    if (el) el.innerHTML = `<div class="alert alert-success">Schema imported — ${storeKind} '${esc(schema.namespace ?? file.name)}' created</div>`;
    toast(`Schema imported from ${file.name}`);
    await loadStores();
  } catch (e) {
    if (el) el.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
    toast(`Import failed: ${e.message}`, 'error');
  }
}

async function adminExportKvSchema(ns) {
  try {
    // Unified export resolves the kind from the stored schema.
    const blob = await Api.exportSchema(ns);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${ns}-kv-schema.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(a.href);
    toast(`KV schema for '${ns}' downloaded`);
  } catch (e) {
    toast(`Export failed: ${e.message}`, 'error');
  }
}

// ── Admin index panel ─────────────────────────────────────────────────────────

const vqState = {
  retriedPage:     1,
  retriedPageSize: 20,
  nsPage:          1,
  nsPageSize:      20,
  selectedNs:      '',
  nsMode:          'all',  // 'all' | 'retried'
  maxRetries:      0,
};

async function loadAdminFieldPanel() {
  const panel = document.getElementById('admin-field-panel');
  if (!panel) return;
  const empty = indexTabEmptyHtml('field indexes', hasFieldIndexes);
  if (empty) { panel.innerHTML = empty; return; }
  const ns = fieldScopeNs();
  panel.innerHTML = `
    ${guideField()}
    <div class="admin-actions">
      <button class="btn btn-secondary" onclick="adminIndexRefresh()">↻ Refresh</button>
      <span class="text-muted" style="font-size:12px">${ns
        ? `Showing <strong>${esc(ns)}</strong> only. Clear the selection in the sidebar (×) to see every store.`
        : 'All stores. Select one in the sidebar (or click its name) to see only that store.'}</span>
    </div>
    <div id="admin-index-builds"></div>
    <div id="admin-index-updates"></div>
    <div id="admin-index-health"></div>
    <div id="admin-index-waste"></div>
    <div id="admin-index-operations"></div>
  `;
  await refreshFieldIndexes();
}

/** The store the Field Indexes tab is limited to, or null for every store. */
function fieldScopeNs() {
  return state.selectedStore && hasFieldIndexes(state.selectedStore) ? state.selectedStore.namespace : null;
}

/** Refresh whichever index tab is open (index actions call this when they finish). */
function adminIndexRefresh() {
  return state.adminTab === 'vector' ? refreshVectorIndexes() : refreshFieldIndexes();
}

async function refreshFieldIndexes() {
  const builds = document.getElementById('admin-index-builds');
  const waste  = document.getElementById('admin-index-waste');
  const ops    = document.getElementById('admin-index-operations');
  if (!ops) return;
  const [progress, wasteRes] = await Promise.all([
    Api.indicesProgress().catch(() => null),
    Api.indexWaste().catch(() => null),
  ]);
  const ns = fieldScopeNs();
  const inScope = (n) => ns == null || n === ns;
  if (builds) builds.innerHTML = renderAttributeBuildsSection((progress?.attribute_builds ?? []).filter(b => inScope(b.id?.namespace)));
  if (wasteRes) wasteRes.namespaces = (wasteRes.namespaces ?? []).filter(n => inScope(n.namespace));
  if (waste)  waste.innerHTML  = renderIndexWasteSection(wasteRes);
  ops.innerHTML = renderFieldOpsSection();
  // Health fans out one request per indexed namespace, so it loads on its own
  // and a failure there never blanks the rest of the panel.
  loadFieldIndexHealth();
}

// ── Field index health / repair ───────────────────────────────────────────────
//
// The per-query `degraded_fields` warning tells a *caller* their answer may be
// short; this tells an operator which indices to repair. Loaded on every panel
// refresh so a degraded index is visible without anyone having to click.

async function loadFieldIndexHealth() {
  const el = document.getElementById('admin-index-health');
  if (!el) return;

  const scope = fieldScopeNs();
  const namespaces = state.stores
    .filter(s => (s.indices?.length ?? 0) > 0 && (scope == null || s.namespace === scope))
    .map(s => s.namespace);

  if (!namespaces.length) { el.innerHTML = ''; return; }

  el.innerHTML = '<div class="spinner"></div>';
  const results = await fetchFieldIndexHealth(namespaces);
  el.innerHTML = renderFieldIndexHealthSection(results);
  renderFieldIndexUpdates(results);
}

/** The indexed stores the Field Indexes tab shows (all, or the selected one). */
function fieldIndexNamespaces() {
  const scope = fieldScopeNs();
  return state.stores
    .filter(s => (s.indices?.length ?? 0) > 0 && (scope == null || s.namespace === scope))
    .map(s => s.namespace);
}

function fetchFieldIndexHealth(namespaces) {
  return Promise.all(namespaces.map(ns =>
    Api.indexHealth(ns)
      .then(data => ({ ns, data }))
      .catch(e => ({ ns, error: e.message }))
  ));
}

// ── Field index updates: the field-index worker's progress ────────────────────
//
// A write queues its field-index changes and returns; a background worker
// applies them, and queries read only what it has applied. This panel shows,
// per field, how much is waiting and for how long, how fast it is being
// applied, and who applied it — so a lagging index is visible, not guessed at.

/** The queue length past which writers apply changes themselves (engine QUEUE_CAP). */
const FIELD_QUEUE_CAP = 65536;
/** A field whose oldest pending change is older than this reads as behind. */
const FIELD_LAG_BEHIND_MS = 1000;

const fiu = {
  live: false,
  timer: null,
  // `${ns}/${field_id}` → { at: ms, applied: total applied } from the last sample.
  last: new Map(),
};

function fieldAppliedTotal(q) {
  return (q.applied_by_worker ?? 0) + (q.applied_by_writers ?? 0) + (q.applied_by_barriers ?? 0);
}

function renderFieldIndexUpdates(results) {
  const el = document.getElementById('admin-index-updates');
  if (!el) return;
  const now = Date.now();
  const rows = [];
  let pendingTotal = 0;
  let behind = 0;

  results.forEach(r => {
    (r.data?.fields ?? []).forEach(f => {
      const q = f.apply_queue;
      if (!q) return; // inactive: nothing is applied to it
      const key = `${r.ns}/${f.field_id}`;
      const applied = fieldAppliedTotal(q);
      const prev = fiu.last.get(key);
      fiu.last.set(key, { at: now, applied });
      const rate = prev && now > prev.at ? ((applied - prev.applied) * 1000) / (now - prev.at) : null;

      pendingTotal += q.pending;
      const isBehind = q.oldest_pending_ms >= FIELD_LAG_BEHIND_MS;
      if (isBehind) behind++;
      const status = q.pending === 0
        ? '<span class="badge badge-indexed" title="Every write that has returned is in this index.">✓ Caught up</span>'
        : isBehind
          ? `<span class="badge badge-error" title="The oldest waiting change is over ${FIELD_LAG_BEHIND_MS / 1000} s old: queries on this field are missing recent writes.">⚠ Behind</span>`
          : '<span class="badge badge-attr" title="Changes are waiting and being applied; queries may miss the newest writes for a moment.">Applying</span>';

      const pct = Math.min(100, (q.pending / FIELD_QUEUE_CAP) * 100);
      const pendingCell = `
        <div class="text-mono" style="text-align:right">${fmt(q.pending)}</div>
        <div class="progress-wrap" title="${fmt(q.pending)} of the ${fmt(FIELD_QUEUE_CAP)} changes a field may queue before writers apply them themselves">
          <div class="progress-bar" style="width:${pct.toFixed(1)}%"></div>
        </div>`;
      const lag = q.pending === 0
        ? '<span class="text-muted">—</span>'
        : `<span class="text-mono ${isBehind ? 'stat-val bad' : ''}">${fmtLagMs(q.oldest_pending_ms)}</span>`;
      const rateCell = rate == null
        ? '<span class="text-muted" title="Shown from the second refresh on">…</span>'
        : `<span class="text-mono">${fmt(Math.round(rate))}/s</span>`;

      rows.push({ behind: isBehind, pending: q.pending, html: `
        <tr>
          ${nsCell(r.ns)}
          <td class="text-mono">${esc(f.field_name)}</td>
          <td>${status}</td>
          <td style="min-width:110px">${pendingCell}</td>
          <td style="text-align:right">${lag}</td>
          <td style="text-align:right">${rateCell}</td>
          <td style="text-align:right" class="text-mono" title="Applied by the field-index worker">${fmt(q.applied_by_worker)}</td>
          <td style="text-align:right" class="text-mono ${q.applied_by_writers > 0 ? 'stat-val warn' : ''}" title="Applied by writers themselves: the queue passed its cap (the worker had fallen behind) or no worker was running. A growing number means the worker cannot keep up.">${fmt(q.applied_by_writers)}</td>
          <td style="text-align:right" class="text-mono" title="Applied by the index checkpoint (before it records its offset) or an explicit sync">${fmt(q.applied_by_barriers)}</td>
          <td style="text-align:right" class="text-mono" title="The highest write sequence number whose change this field has applied">${fmt(q.applied_up_to_seq)}</td>
        </tr>` });
    });
  });

  if (!rows.length) { el.innerHTML = ''; return; }
  // Behind first, then by how much is waiting.
  rows.sort((a, b) => Number(b.behind) - Number(a.behind) || b.pending - a.pending);

  const summary = behind > 0
    ? `<div class="alert alert-warning">⚠ <strong>${fmt(behind)} field ${behind === 1 ? 'index is' : 'indices are'} behind.</strong>
         Queries on ${behind === 1 ? 'it' : 'them'} are missing writes made in the last second or more.</div>`
    : '';
  el.innerHTML = `
    <div class="section">
      <div class="section-header">
        <span class="section-title">FIELD INDEX UPDATES (${fmt(pendingTotal)} pending)</span>
        <button class="btn btn-xs ${fiu.live ? 'btn-accent' : 'btn-ghost'}" onclick="toggleFieldIndexUpdatesLive()"
                title="Refresh this panel every 2 seconds">${fiu.live ? '● Live' : '○ Live'}</button>
      </div>
      <div class="text-muted" style="font-size:12px;margin-bottom:6px">
        A write returns once it is durable; a background worker then applies its field-index changes,
        after a short delay (20 ms by default) so a burst is applied at once. Queries read only what has been applied.
      </div>
      ${summary}
      <div class="tbl-wrap"><table class="tbl">
        <thead><tr>
          <th>Namespace</th><th>Field</th><th>Status</th>
          <th title="Changes written but not yet applied: queries do not see them yet">Pending</th>
          <th style="text-align:right" title="How long the oldest waiting change has waited">Lag</th>
          <th style="text-align:right" title="Changes applied per second since the last refresh">Rate</th>
          <th style="text-align:right" title="Changes the field-index worker applied">By worker</th>
          <th style="text-align:right" title="Changes writers applied themselves: the queue passed its cap or no worker was running. Should stay 0 while the worker keeps up.">By writers</th>
          <th style="text-align:right" title="Changes the index checkpoint (before recording its offset) or an explicit sync applied">By checkpoint</th>
          <th style="text-align:right" title="Highest write sequence number applied">Applied up to seq</th>
        </tr></thead>
        <tbody>${rows.map(r => r.html).join('')}</tbody>
      </table></div>
    </div>`;
}

function fmtLagMs(ms) {
  if (ms < 1000) return `${fmt(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.floor(ms / 60000)} min ${Math.round((ms % 60000) / 1000)} s`;
}

function toggleFieldIndexUpdatesLive() {
  fiu.live = !fiu.live;
  clearInterval(fiu.timer);
  fiu.timer = null;
  if (fiu.live) fiu.timer = setInterval(pollFieldIndexUpdates, 2000);
  pollFieldIndexUpdates();
}

async function pollFieldIndexUpdates() {
  // Stop once the panel is gone (another tab or page).
  if (!document.getElementById('admin-index-updates')) {
    clearInterval(fiu.timer);
    fiu.timer = null;
    fiu.live = false;
    return;
  }
  const namespaces = fieldIndexNamespaces();
  if (!namespaces.length) return;
  renderFieldIndexUpdates(await fetchFieldIndexHealth(namespaces));
}

// Cause and repair mode both matter: a wedged checkpoint worker, a crash after
// bulk loading, and a genuine index fault produce the same symptom but have
// completely different fixes.
const GAP_CAUSES = {
  backstop_reclaim: {
    label: 'backstop reclaim',
    hint:  'WAL GC reclaimed a segment this field still needed — the index-replay watermark had fallen too far behind. Check whether the index checkpoint worker is wedged.',
  },
  no_wal_writes: {
    label: 'no-WAL writes',
    hint:  'The database came up after an unclean shutdown with no-WAL writes outstanding. Those writes have no WAL entries, so repair is necessarily a full rebuild.',
  },
  damaged_index_file: {
    label: 'damaged index file',
    hint:  'The field\'s index files held entries torn by a crash (a power loss, say); they were dropped when the index opened. Rows they held may predate the WAL replay window, so repair is a full rebuild.',
  },
  rejected_update: {
    label: 'rejected update',
    hint:  'A field index refused an update on the write path. The affected keys were captured exactly, so repair is row-scoped.',
  },
};

function renderFieldIndexHealthSection(results) {
  state._healthGaps = [];

  const rows = [];
  let degradedCount = 0;
  let fieldCount    = 0;

  results.forEach(r => {
    if (r.error) {
      rows.push({ degraded: false, html: `
        <tr>
          <td class="text-mono">${esc(r.ns)}</td>
          <td colspan="5" class="text-muted" style="font-size:11px">${esc(r.error)}</td>
        </tr>` });
      return;
    }

    (r.data?.fields ?? []).forEach(f => {
      fieldCount++;
      const gap = f.gap ?? null;
      if (gap) degradedCount++;

      const badges = [
        gap    ? '<span class="badge badge-error">⚠ Degraded</span>'
               : '<span class="badge badge-indexed">✓ Healthy</span>',
        f.active ? '' : '<span class="badge badge-attr" title="Not activated in memory, so not queryable — a different condition from a degraded index.">inactive</span>',
      ].filter(Boolean).join(' ');

      // "never" is not a fault on its own: a field that has taken no writes has
      // nothing to checkpoint.
      const checkpoint = f.checkpoint_offset != null
        ? `<span class="text-mono" title="Raw position ${fmt(f.checkpoint_offset)}">${fmtLogPos(f.checkpoint_offset)}</span>`
        : '<span class="text-muted" title="Never checkpointed — nothing has been persisted for this field yet.">never</span>';

      let gapCell = '<span class="text-muted">—</span>';
      let gapBtn  = '';
      if (gap) {
        const cause = GAP_CAUSES[gap.cause] ?? { label: gap.cause, hint: '' };
        const mode  = gap.repair?.mode === 'row_scoped'
          ? `row-scoped · ${fmt(gap.repair.keys?.length ?? 0)} key${(gap.repair.keys?.length ?? 0) === 1 ? '' : 's'}`
          : 'full rebuild';
        // Detection time answers the first question an operator asks: how long
        // have queries on this field been returning short answers?
        const since = gap.detected_at_ms
          ? `<div class="text-muted" style="font-size:11px">since ${esc(new Date(gap.detected_at_ms).toLocaleString())}</div>`
          : '';
        gapCell = `
          <span class="stat-val bad" title="${esc(cause.hint)}">${esc(cause.label)}</span>
          <span class="text-muted" style="font-size:11px"> · ${esc(mode)}</span>
          ${since}`;
        const idx = state._healthGaps.push({ ns: r.ns, field: f.field_name, gap }) - 1;
        gapBtn = `<button class="btn btn-xs btn-ghost" onclick="showIndexGap(${idx})"
                          title="Full gap record: WAL range, missing segments, worklist">Gap…</button>`;
      }

      rows.push({ degraded: !!gap, html: `
        <tr>
          ${nsCell(r.ns)}
          <td class="text-mono">${esc(f.field_name)}</td>
          <td>${badges}</td>
          <td style="text-align:right">${checkpoint}</td>
          <td>${gapCell}</td>
          <td class="ns-ops-actions gap-8">
            ${gapBtn}
            ${gap ? `<button class="btn btn-xs btn-accent"
                             onclick="adminRepairFieldIndex('${esc(r.ns)}','${esc(f.field_name)}',this)"
                             title="Replay the gap's worklist (or rebuild the field) and clear the gap record">Repair</button>` : ''}
          </td>
        </tr>` });
    });
  });

  if (!rows.length) return '';

  // Degraded first — the whole point of the section is that damage is not
  // something you have to scroll for.
  const ordered = [...rows].sort((a, b) => Number(b.degraded) - Number(a.degraded));

  const banner = degradedCount > 0
    ? `<div class="alert alert-warning">
         ⚠ <strong>${fmt(degradedCount)} field ${degradedCount === 1 ? 'index is' : 'indices are'} incomplete.</strong>
         Queries touching ${degradedCount === 1 ? 'it' : 'them'} return <em>degraded_fields</em> and may be
         missing rows until repaired.
       </div>`
    : '';

  return `
    <div class="section">
      <div class="section-header">
        <span class="section-title">FIELD INDEX HEALTH (${fmt(fieldCount)}${degradedCount > 0 ? ` · ${fmt(degradedCount)} degraded` : ''})</span>
      </div>
      ${banner}
      <div class="tbl-wrap"><table class="tbl">
        <thead><tr>
          <th>Namespace</th><th>Field</th><th>Status</th>
          <th style="text-align:right" title="WAL position (segment @ byte) the field's persisted index reflects: after a crash it replays the WAL from here.">Checkpoint</th>
          <th title="Why the index is incomplete, and what repair it needs.">Gap</th>
          <th>Operations</th>
        </tr></thead>
        <tbody>${ordered.map(r => r.html).join('')}</tbody>
      </table></div>
    </div>
  `;
}

function showIndexGap(idx) {
  const entry = state._healthGaps?.[idx];
  if (!entry) return;
  openModal(`
    <div class="modal-title">Gap Record — ${esc(entry.ns)} / ${esc(entry.field)}</div>
    ${entry.gap.to ? `
    <div class="stat-row"><span class="stat-key" title="The WAL range the field is missing updates from (positions: segment @ byte).">WAL Range</span>
      <span class="stat-val" style="font-size:12px">${fmtLogPos(entry.gap.from)} → ${fmtLogPos(entry.gap.to)}</span></div>` : ''}
    ${(entry.gap.missing_segments ?? []).length ? `
    <div class="stat-row"><span class="stat-key" title="WAL segment files that were gone when the gap was found.">Missing Segments</span>
      <span class="stat-val" style="font-size:12px">${entry.gap.missing_segments.map(fmt).join(', ')}</span></div>` : ''}
    <div class="json-view" style="max-height:60vh;overflow:auto;padding:12px">${prettyJson(entry.gap)}</div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Close</button>
    </div>
  `);
}

async function adminRepairFieldIndex(ns, field, btn) {
  if (!confirm(`Repair the "${field}" index of "${ns}"?\n\nThis re-reads each affected key's current value — it is safe to run more than once. A full rebuild scans the namespace and can take a while on a large store.`)) return;
  btn.disabled = true;
  const original = btn.textContent;
  btn.textContent = 'Repairing…';
  try {
    const res = await Api.attributeRepair(ns, field);
    if (res?.status === 'not_degraded') {
      toast(`"${field}" had no outstanding gap — nothing to repair`);
    } else {
      const o = res?.result ?? {};
      const detail = o.outcome === 'row_scoped'
        ? `${fmt(o.reindexed)} reindexed, ${fmt(o.absent)} absent of ${fmt(o.keys_total)} keys`
        : o.outcome === 'full_rebuild'
          ? `full rebuild — ${fmt(o.scanned)} keys scanned`
          : 'done';
      toast(`Repaired "${ns}" / "${field}": ${detail}`);
    }
    loadFieldIndexHealth();
  } catch (e) {
    toast('Repair failed: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = original;
  }
}

function renderAttributeBuildsSection(builds) {
  const rows = builds.map(b => {
    const field  = b.id?.field ?? '?';
    const ns     = b.id?.namespace ?? '?';
    const status = (b.status ?? 'Unknown').toLowerCase();
    const pct    = b.total > 0 ? (b.indexed / b.total * 100) : 0;
    const statusHtml = status === 'running'
      ? `<div style="display:flex;align-items:center;gap:8px">
           <div class="progress-wrap" style="width:100px;display:inline-block">
             <div class="progress-bar" style="width:${pct.toFixed(1)}%"></div>
           </div>
           <span style="font-size:11px;color:var(--text-2)">${pct.toFixed(1)}%</span>
         </div>`
      : status === 'complete'
        ? '<span class="badge badge-indexed">✓ Complete</span>'
        : `<span class="badge badge-error">${esc(b.status ?? 'Unknown')}</span>`;

    return `
      <tr>
        ${nsCell(ns)}
        <td class="text-mono">${esc(field)}</td>
        <td>${statusHtml}</td>
        <td style="text-align:right">${fmt(b.indexed)} / ${fmt(b.total)}</td>
        <td style="text-align:right">${b.failed > 0 ? `<span class="stat-val bad">${fmt(b.failed)}</span>` : '<span class="text-muted">0</span>'}</td>
        <td class="text-muted" style="font-size:11px;max-width:180px;overflow:hidden;text-overflow:ellipsis">${b.last_error ? esc(b.last_error) : '—'}</td>
      </tr>`;
  }).join('');

  return `
    <div class="section">
      <div class="section-header">
        <span class="section-title">ACTIVE INDEX BUILDS (${builds.length})</span>
      </div>
      ${builds.length === 0
        ? '<div class="text-muted" style="padding:8px 0">No active index builds</div>'
        : `<div class="tbl-wrap"><table class="tbl">
            <thead><tr>
              <th>Namespace</th><th>Field</th><th>Progress</th>
              <th style="text-align:right">Indexed / Total</th>
              <th style="text-align:right">Failed</th><th>Last Error</th>
            </tr></thead>
            <tbody>${rows}</tbody>
          </table></div>`}
    </div>
  `;
}

function renderVectorQueueSummarySection(summary) {
  const totalPending    = summary?.total_pending    ?? 0;
  const totalActionable = summary?.total_actionable ?? 0;
  const totalRetrying   = summary?.total_retrying   ?? 0;
  const totalExhausted  = summary?.total_exhausted  ?? 0;
  const maxRetries      = summary?.max_retries_configured ?? '—';

  const exhaustedClass = totalExhausted > 0 ? 'bad'  : 'good';
  const pendingClass   = totalPending   > 0 ? 'warn' : 'good';
  const retryingClass  = totalRetrying  > 0 ? 'warn' : '';

  return `
    <div class="section">
      <div class="section-header">
        <span class="section-title">VECTOR QUEUE TOTALS</span>
      </div>
      <div class="admin-grid" style="max-width:480px">
        <div class="admin-card">
          <div class="stat-row"><span class="stat-key" title="Max embedding attempts per queue entry before it becomes exhausted (vector_index.max_retries config).">Max Retries</span>
            <span class="stat-val">${maxRetries}</span></div>
          <div class="stat-row"><span class="stat-key" title="Documents enqueued and awaiting embedding across all namespaces (actionable + retrying + exhausted).">Total Pending</span>
            <span class="stat-val ${pendingClass}">${fmt(totalPending)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Entries the worker will process now — not yet failed, or past their retry back-off.">Actionable</span>
            <span class="stat-val">${fmt(totalActionable)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Entries that failed at least once but are still within the retry budget (waiting out back-off).">Retrying</span>
            <span class="stat-val ${retryingClass}">${fmt(totalRetrying)}</span></div>
          <div class="stat-row"><span class="stat-key" title="Entries that spent their retry budget — stuck until manually reset (Retry Failed) or removed.">Exhausted</span>
            <span class="stat-val ${exhaustedClass}">${fmt(totalExhausted)}</span></div>
        </div>
      </div>
    </div>
  `;
}

function renderFieldOpsSection() {
  const scope = fieldScopeNs();
  const stores = state.stores.filter(s => (s.indices?.length ?? 0) > 0 && (scope == null || s.namespace === scope));
  const rows = stores.map(s => {
    const ns = s.namespace;
    const indicesHtml = s.indices.map(ix =>
      `<span class="badge badge-attr" style="margin-right:2px">${esc(ix.field)} <span style="opacity:.6">${esc(fieldTypeLabel(ix.index_type, ix.list))}</span></span>`
    ).join('');
    return `
      <tr>
        ${nsCell(ns)}
        <td>${indicesHtml}</td>
        <td class="ns-ops-actions gap-8">
          <button class="btn btn-xs btn-ghost" onclick="toggleFieldBlobStats('${esc(ns)}',this)"
                  title="On-disk blob growth/waste per field (the per-field detail of Field Index Waste above)">Blob Stats ▾</button>
          <button class="btn btn-xs btn-ghost" onclick="toggleRowMapStats('${esc(ns)}',this)"
                  title="Row IDs held by deleted documents — what Reindex All would free (counts documents with a key scan)">Row Map ▾</button>
          <button class="btn btn-xs btn-ghost" onclick="showReindexDocFieldModal('${esc(ns)}')"
                  title="Reindex one field of a single document (synchronous)">Reindex Doc…</button>
          <button class="btn btn-xs btn-ghost" onclick="adminAttrReindexAll('${esc(ns)}',this)"
                  title="Drop and rebuild all field indices (async 202)">Reindex All</button>
          <button class="btn btn-xs btn-danger" onclick="adminAttrDropAll('${esc(ns)}',this)"
                  title="Drop all field indices without rebuilding (async 202)">Drop All</button>
        </td>
      </tr>
      <tr id="blob-row-${esc(ns)}" style="display:none">
        <td colspan="3" id="blob-cell-${esc(ns)}" style="padding:0"></td>
      </tr>
      <tr id="rowmap-row-${esc(ns)}" style="display:none">
        <td colspan="3" id="rowmap-cell-${esc(ns)}" style="padding:0"></td>
      </tr>`;
  }).join('');

  return `
    <div class="section">
      <div class="section-header"><span class="section-title">FIELD INDEX OPERATIONS (${stores.length})</span></div>
      <div class="tbl-wrap">
        <table class="tbl ns-ops-tbl">
          <colgroup>
            <col class="ns-ops-col-ns"><col><col class="ns-ops-col-actions">
          </colgroup>
          <thead><tr>
            <th>Namespace</th><th>Indexed Fields</th><th>Operations</th>
          </tr></thead>
          <tbody>${rows || '<tr><td colspan="3" class="text-muted" style="padding:14px 12px">No stores with field indices</td></tr>'}</tbody>
        </table>
      </div>
    </div>
  `;
}

/**
 * The embedding-queue browser: every retried entry across stores (no `ns`), or
 * one store's entries.
 */
function renderVqBrowserHtml(ns) {
  return `
    <div class="section">
      <div class="section-header">
        <span class="section-title">QUEUE BROWSER</span>
      </div>
      <div class="vq-browser-bar">
        ${ns ? `
          <select id="vq-ns-mode">
            <option value="all">All entries</option>
            <option value="retried">Retried only</option>
          </select>
          <button class="btn btn-ghost" onclick="vqBrowseNs(1)">Browse ${esc(ns)}</button>`
        : `<button class="btn btn-ghost" onclick="vqLoadRetried(1)">All Retried Entries</button>
           <span style="color:var(--text-3);font-size:12px">Open a store to browse all of its entries.</span>`}
      </div>
      <div id="vq-browser-result"></div>
    </div>
  `;
}

// ── Namespace index operations (async 202) ────────────────────────────────────

async function adminAttrReindexAll(ns, btn) {
  if (!confirm(`Drop and rebuild all field indices for "${ns}"?\n\nThis runs in the background as a reindex_all job, which cannot be cancelled — monitor progress in Active Index Builds or Admin → Lifecycle. It also frees the row IDs of deleted documents (see Row Map). Queries on an index list it in degraded_fields until its build finishes; a run interrupted by a restart is finished when the server starts again.`)) return;
  btn.disabled = true;
  try {
    await Api.attributeReindexAll(ns);
    toast(`Job reindex_all started for "${ns}" (Admin → Lifecycle)`);
    adminIndexRefresh();
    afterJobStarted(ns).then(adminIndexRefresh);
  } catch (e) {
    toast('Failed: ' + e.message, 'error');
    btn.disabled = false;
  }
}

async function adminAttrDropAll(ns, btn) {
  if (!confirm(`Drop all field indices for "${ns}"?\n\nThis cannot be undone. With no index left, the store's row map is reset too.`)) return;
  btn.disabled = true;
  try {
    await Api.attributeDropAll(ns);
    toast(`Dropping all field indices of "${ns}"…`);
    await afterJobStarted(ns);
    toast(`All field indices dropped for "${ns}"`);
    adminIndexRefresh();
  } catch (e) {
    toast('Failed: ' + e.message, 'error');
    btn.disabled = false;
  }
}

async function adminVectorReindexAll(ns, btn) {
  if (!confirm(`Re-enqueue all documents in "${ns}" for embedding?\n\nThis runs in the background.`)) return;
  btn.disabled = true;
  try {
    await Api.vectorReindexAll(ns);
    toast(`Job vector_reindex started for "${ns}" (Admin → Lifecycle)`);
    adminIndexRefresh();
    afterJobStarted(ns).then(adminIndexRefresh);
  } catch (e) {
    toast('Failed: ' + e.message, 'error');
    btn.disabled = false;
  }
}

async function adminVectorReindexFailed(ns, btn) {
  if (!confirm(`Reset retry counter for exhausted queue entries in "${ns}"?`)) return;
  btn.disabled = true;
  try {
    const r = await Api.vectorReindexFailed(ns);
    toast(`${r?.retried ?? 0} entries reset in "${ns}"`);
    adminIndexRefresh();
  } catch (e) {
    toast('Failed: ' + e.message, 'error');
    btn.disabled = false;
  }
}

async function adminVectorDropAll(ns, btn) {
  if (!confirm(`Disable semantic search and drop all vector index data for "${ns}"?\n\nThis cannot be undone.`)) return;
  btn.disabled = true;
  try {
    await Api.vectorDropAll(ns);
    toast(`Semantic search is off for "${ns}"; removing its vector index…`);
    await loadStores();
    await afterJobStarted(ns);
    toast(`Vector index dropped for "${ns}"`);
    adminIndexRefresh();
  } catch (e) {
    toast('Failed: ' + e.message, 'error');
    btn.disabled = false;
  }
}

// ── Single-document reindex (synchronous) ─────────────────────────────────────

function showReindexDocFieldModal(ns) {
  const store   = state.stores.find(s => s.namespace === ns);
  const indices = store?.indices ?? [];
  if (!indices.length) { toast(`"${ns}" has no indexed fields`, 'error'); return; }
  const fieldOpts = indices.map(ix =>
    `<option value="${esc(ix.field)}">${esc(ix.field)} (${esc(fieldTypeLabel(ix.index_type, ix.list))})</option>`
  ).join('');
  openModal(`
    <div class="modal-title">Reindex Field — ${esc(ns)}</div>
    <div class="modal-section">
      <p class="text-muted" style="margin-bottom:12px">
        Re-derive one field's value for a single document from its current stored
        bytes and rewrite just that index entry. The document is not rewritten and
        no other field or vector index is touched.
      </p>
      <div class="form-group" style="margin-bottom:14px">
        <label>FIELD</label>
        <select id="rd-field" style="max-width:280px">${fieldOpts}</select>
      </div>
      <div class="form-group">
        <label>DOCUMENT ID</label>
        <input type="text" id="rd-doc" placeholder="document id" style="max-width:280px" />
      </div>
    </div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-accent" onclick="submitReindexDocField('${esc(ns)}')">Reindex Field</button>
    </div>
  `);
  setTimeout(() => document.getElementById('rd-doc')?.focus(), 50);
}

async function submitReindexDocField(ns) {
  const field = document.getElementById('rd-field')?.value;
  const docId = document.getElementById('rd-doc')?.value.trim();
  if (!field) { toast('No indexed field selected', 'error'); return; }
  if (!docId) { toast('Document id is required', 'error'); return; }
  try {
    await Api.attributeReindexDoc(ns, field, docId);
    closeModal();
    toast(`Field '${field}' reindexed for doc ${docId}`);
  } catch (e) { toast(e.message, 'error'); }
}

function showReindexDocVectorModal(ns) {
  openModal(`
    <div class="modal-title">Reindex Vector — ${esc(ns)}</div>
    <div class="modal-section">
      <p class="text-muted" style="margin-bottom:12px">
        Re-enqueue a single document for embedding. The worker picks it up on its
        next pass — monitor progress in Vector Queue Totals / Queue Browser.
      </p>
      <div class="form-group">
        <label>DOCUMENT ID</label>
        <input type="text" id="rvd-doc" placeholder="document id" style="max-width:280px" />
      </div>
    </div>
    <div class="modal-actions">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-accent" onclick="submitReindexDocVector('${esc(ns)}')">Re-enqueue</button>
    </div>
  `);
  setTimeout(() => document.getElementById('rvd-doc')?.focus(), 50);
}

async function submitReindexDocVector(ns) {
  const docId = document.getElementById('rvd-doc')?.value.trim();
  if (!docId) { toast('Document id is required', 'error'); return; }
  try {
    const r = await Api.vectorReindexDoc(ns, docId);
    closeModal();
    if (r?.status === 'skipped_empty_text') {
      toast(`Doc ${docId} skipped — no embeddable text`);
    } else {
      toast(`Doc ${docId} re-enqueued for embedding`);
    }
    adminIndexRefresh();
  } catch (e) { toast(e.message, 'error'); }
}

// ── Per-field blob stats (drill-down of fleet-wide Field Index Waste) ─────────

// Row map: the dense numbering of documents the field indices use. It never
// frees an ID on its own, so after many deletes it holds the IDs of documents
// that no longer exist; Reindex All frees them. Loaded on demand — the server
// counts live documents with a key scan.
async function toggleRowMapStats(ns, btn) {
  const row  = document.getElementById(`rowmap-row-${ns}`);
  const cell = document.getElementById(`rowmap-cell-${ns}`);
  if (!row || !cell) return;
  if (row.style.display !== 'none') {
    row.style.display = 'none';
    btn.textContent = 'Row Map ▾';
    return;
  }
  row.style.display = '';
  btn.textContent = 'Row Map ▴';
  cell.innerHTML = '<div class="spinner" style="margin:12px"></div>';
  try {
    cell.innerHTML = renderRowMapDetail(await Api.rowmapStats(ns));
  } catch (e) {
    cell.innerHTML = `<div class="alert alert-error" style="margin:8px">${esc(e.message)}</div>`;
  }
}

function renderRowMapDetail(d) {
  const wrap = (inner) => `<div style="padding:8px 12px;background:var(--bg-2);border-top:1px solid var(--border)">${inner}</div>`;
  if (!d?.uses_row_map) {
    return wrap(`<div class="text-muted" style="font-size:12px">
      No row map: this store's row IDs come from its <span class="text-mono">u64</span> keys,
      or its indices were never built. Nothing to compact.</div>`);
  }
  const alloc = d.ids_allocated ?? 0, live = d.live_docs ?? 0, dead = d.dead_ids ?? 0;
  const deadFrac = alloc > 0 ? dead / alloc : 0;
  const deadCls = deadFrac >= 0.5 ? 'bad' : deadFrac >= 0.2 ? 'warn' : 'good';
  const stat = (k, v, cls, tip) => `<span class="stat-key" style="margin-left:12px" title="${esc(tip)}">${k}</span>
    <span class="stat-val ${cls ?? ''}">${v}</span>`;
  return wrap(`
    <div class="text-muted" style="font-size:11px;margin-bottom:6px">
      Every document a field index has seen keeps a row ID, deleted or not.
      <strong>Reindex All</strong> frees the IDs of deleted documents and shrinks these files.
    </div>
    <div class="sys-store-meta">
      ${stat('IDs allocated', fmt(alloc), '', 'Row IDs handed out: every document ever indexed, live or deleted.')}
      ${stat('live documents', fmt(live), '', 'Documents in the store now.')}
      ${stat('dead IDs', `${fmt(dead)} (${(deadFrac * 100).toFixed(1)}%)`, deadCls, 'IDs held by documents that no longer exist. Reindex All frees them.')}
      ${stat('on disk', fmtBytes(d.bytes_on_disk), '', 'Size of the row map files.')}
    </div>`);
}

async function toggleFieldBlobStats(ns, btn) {
  const row  = document.getElementById(`blob-row-${ns}`);
  const cell = document.getElementById(`blob-cell-${ns}`);
  if (!row || !cell) return;

  if (row.style.display !== 'none') {
    row.style.display = 'none';
    btn.textContent = 'Blob Stats ▾';
    return;
  }
  row.style.display = '';
  btn.textContent = 'Blob Stats ▴';
  cell.innerHTML = '<div class="spinner" style="margin:12px"></div>';

  const store  = state.stores.find(s => s.namespace === ns);
  const fields = (store?.indices ?? []).map(ix => ix.field);
  if (!fields.length) {
    cell.innerHTML = '<div class="text-muted" style="padding:8px 12px">No indexed fields</div>';
    return;
  }
  try {
    const results = await Promise.all(fields.map(f =>
      Api.fieldBlobStats(ns, f)
        .then(data => ({ field: f, data }))
        .catch(e => ({ field: f, error: e.message }))
    ));
    cell.innerHTML = renderBlobStatsDetail(results);
  } catch (e) {
    cell.innerHTML = `<div class="alert alert-error" style="margin:8px">${esc(e.message)}</div>`;
  }
}

function renderBlobStatsDetail(results) {
  const wasteCell = (ratio, threshold) => {
    if (ratio == null) return '<span class="text-muted">—</span>';
    const pct = ratio * 100;
    const cls = ratio >= threshold ? 'bad' : pct >= threshold * 50 ? 'warn' : 'good';
    return `<span class="stat-val ${cls}">${pct.toFixed(1)}%</span>`;
  };

  const rows = results.map(r => {
    if (r.error) {
      return `<tr>
        <td class="text-mono">${esc(r.field)}</td>
        <td colspan="3" class="text-muted" style="font-size:11px">${esc(r.error)}</td>
      </tr>`;
    }
    const d  = r.data;
    const th = d.waste_threshold ?? 0;
    return `<tr>
      <td class="text-mono">${esc(r.field)}
        ${d.over_threshold ? '<span class="badge badge-error">over threshold</span>' : ''}</td>
      <td style="text-align:right">${fmt(d.distinct_values)}</td>
      <td style="text-align:right">
        ${fmtBytes(d.bitmap_live_bytes)} / ${fmtBytes(d.bitmap_logical_bytes)}
        &nbsp;${wasteCell(d.bitmap_waste_ratio, th)}</td>
      <td style="text-align:right">
        ${fmtBytes(d.keymap_live_bytes)} / ${fmtBytes(d.keymap_logical_bytes)}
        &nbsp;${wasteCell(d.keymap_waste_ratio, th)}</td>
    </tr>`;
  }).join('');

  const threshold = results.find(r => r.data)?.data?.waste_threshold;
  const thPct = threshold != null ? ` · compaction threshold ${(threshold * 100).toFixed(0)}%` : '';

  return `
    <div style="padding:8px 12px;background:var(--bg-2);border-top:1px solid var(--border)">
      <div class="text-muted" style="font-size:11px;margin-bottom:6px">
        On-disk blob growth — <strong>live / logical</strong> bytes and waste ratio per field.
        The per-field detail of the <strong>Field Index Waste</strong> section above;
        a large high-waste bitmap is the signal to run a Field Index Checkpoint${thPct}.
      </div>
      <table class="tbl" style="width:100%">
        <thead><tr>
          <th>Field</th>
          <th style="text-align:right">Distinct</th>
          <th style="text-align:right">Bitmap live / logical</th>
          <th style="text-align:right">Keymap live / logical</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

async function vqLoadRetried(page) {
  vqState.retriedPage = page;
  const result = document.getElementById('vq-browser-result');
  if (!result) return;
  result.innerHTML = '<div class="spinner" style="margin:12px 0"></div>';
  try {
    const data = await Api.vectorQueueRetried(page, vqState.retriedPageSize);
    result.innerHTML = renderVqTable(data, page, vqState.retriedPageSize, null, null, vqState.maxRetries);
  } catch (e) {
    result.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

async function vqBrowseNs(page) {
  const modeSelect = document.getElementById('vq-ns-mode');
  const ns   = vops.ns;
  const mode = modeSelect?.value ?? vqState.nsMode;
  if (!ns) return;

  vqState.selectedNs = ns;
  vqState.nsMode     = mode;
  vqState.nsPage     = page;

  const result = document.getElementById('vq-browser-result');
  if (!result) return;
  result.innerHTML = '<div class="spinner" style="margin:12px 0"></div>';

  try {
    const data = mode === 'retried'
      ? await Api.vectorQueueRetriedByNamespace(ns, page, vqState.nsPageSize)
      : await Api.vectorQueueByNamespace(ns, page, vqState.nsPageSize);
    result.innerHTML = renderVqTable(data, page, vqState.nsPageSize, ns, mode, vqState.maxRetries);
  } catch (e) {
    result.innerHTML = `<div class="alert alert-error">${esc(e.message)}</div>`;
  }
}

function renderVqTable(data, page, pageSize, ns, mode, maxRetries) {
  const entries    = data?.entries ?? [];
  const total      = data?.total   ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const isNsMode   = !!ns;

  const subtitle = isNsMode
    ? `Namespace <strong style="color:var(--text)">${esc(ns)}</strong> &mdash; ${mode === 'retried' ? 'Retried entries' : 'All entries'} (${fmt(total)} total)`
    : `All retried entries across namespaces (${fmt(total)} total)`;

  const header = `<div style="margin-bottom:8px;font-size:12px;color:var(--text-2)">${subtitle}</div>`;

  if (entries.length === 0) {
    return header + '<div class="text-muted" style="padding:8px 0">No entries found</div>';
  }

  const rows = entries.map(e => {
    const docId      = esc(e.doc_id_str ?? e.doc_id_hex);
    const isExhausted = maxRetries > 0 && e.retry_count >= maxRetries;
    const retryClass  = isExhausted ? 'bad' : e.retry_count > 0 ? 'warn' : '';
    return `
      <tr>
        <td style="font-family:monospace;font-size:11px">${esc(e.namespace)}</td>
        <td style="font-family:monospace;font-size:11px;color:var(--text-2)">${docId}</td>
        <td style="text-align:center">
          <span class="stat-val ${retryClass}" style="font-size:12px">${e.retry_count}</span>
        </td>
        <td class="vq-preview">${esc(e.text_preview)}</td>
        <td style="white-space:nowrap">
          ${isExhausted ? `<button class="btn btn-xs btn-accent" style="margin-right:4px"
                  title="Reset this entry so it will be re-indexed"
                  onclick="vqRetryEntry('${esc(e.namespace)}','${esc(e.doc_id_hex)}',this)">Re-index</button>` : ''}
          <button class="btn btn-xs btn-danger"
                  onclick="vqDeleteEntry('${esc(e.namespace)}','${esc(e.doc_id_hex)}',this)">
            Remove
          </button>
        </td>
      </tr>`;
  }).join('');

  const prevHandler = isNsMode ? `vqBrowseNs(${page - 1})` : `vqLoadRetried(${page - 1})`;
  const nextHandler = isNsMode ? `vqBrowseNs(${page + 1})` : `vqLoadRetried(${page + 1})`;

  const pagination = totalPages > 1 ? `
    <div class="vq-pagination">
      <button class="pagination-btn" ${page <= 1 ? 'disabled' : ''} onclick="${prevHandler}">← Prev</button>
      <span>Page ${page} of ${totalPages}</span>
      <button class="pagination-btn" ${page >= totalPages ? 'disabled' : ''} onclick="${nextHandler}">Next →</button>
    </div>` : '';

  return `
    ${header}
    <div style="overflow-x:auto">
      <table class="vq-table">
        <thead><tr>
          <th>Namespace</th>
          <th>Doc ID</th>
          <th style="text-align:center">Retries</th>
          <th>Text Preview</th>
          <th></th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    ${pagination}`;
}

async function vqDeleteEntry(ns, idHex, btn) {
  if (!confirm(`Remove queue entry for doc "${idHex}" in namespace "${ns}"?`)) return;
  btn.disabled = true;
  try {
    await Api.vectorQueueDeleteEntry(ns, idHex);
    btn.closest('tr').remove();
    toast('Queue entry removed');
  } catch (e) {
    toast('Failed to remove entry: ' + e.message, 'error');
    btn.disabled = false;
  }
}

async function vqRetryEntry(ns, idHex, btn) {
  btn.disabled = true;
  btn.textContent = '…';
  try {
    await Api.vectorQueueRetryEntry(ns, idHex);
    btn.textContent = 'Re-queued';
    btn.classList.replace('btn-accent', 'btn-ghost');
    toast('Entry re-queued for indexing');
  } catch (e) {
    toast('Failed to re-index entry: ' + e.message, 'error');
    btn.disabled = false;
    btn.textContent = 'Re-index';
  }
}


// ── Bootstrap ─────────────────────────────────────────────────────────────────
async function init() {
  const url = rememberedApiUrl() ?? ownApiUrl();
  state.baseUrl = url;
  document.getElementById('base-url-input').value = url;
  Api.setBaseUrl(url);
  await connect();
}

document.addEventListener('DOMContentLoaded', init);

// ── Enter-key submit ──────────────────────────────────────────────────────────
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Enter') return;
  const target = e.target;
  if (target.tagName !== 'INPUT' || target.type === 'checkbox' || target.type === 'radio') return;

  // Walk up through progressively wider containers, click the first primary button found.
  for (const selector of ['.form-row', '.sub-panel', '#modal-content', '.topbar-url']) {
    const container = target.closest(selector);
    if (!container) continue;
    const btn = container.querySelector('.btn-accent:not([disabled])');
    if (btn) { btn.click(); e.preventDefault(); return; }
  }
});

// ── Esc-key dismiss ───────────────────────────────────────────────────────────
// Any pop-up (incl. query-result payload views) shares the #modal overlay, so a
// single handler dismisses whichever one is open.
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  if (document.getElementById('modal')?.classList.contains('open')) {
    closeModal();
    e.preventDefault();
  }
});
