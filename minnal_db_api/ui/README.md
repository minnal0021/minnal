# minnal's web console

The web console is the browser interface of the minnal server. It manages stores, browses and edits documents, runs predicate and semantic queries, and shows how the server is doing. Everything it does goes through minnal's [REST API](../README.md).

The console is part of the server program, so there is nothing to install. Start the server and open `/ui/` at its address, by default <http://localhost:8080/ui/>.

**The console has no login, as the API has none.** Whoever can reach the server can read, change and delete everything. Set `[api] listen_addr = "127.0.0.1:8080"` in the server's config to allow only programs on the same machine.

---

## Table of Contents

- [What it does](#what-it-does)
- [How it finds the API](#how-it-finds-the-api)
- [Vector-index settings](#vector-index-settings)
- [Vector Indexes](#vector-indexes)
- [Changing the console](#changing-the-console)
- [Troubleshooting](#troubleshooting)

---

## What it does

The console is organised into four tabs, each mapping onto a part of the minnal REST API:

| Tab | Purpose |
|---|---|
| **Schema** | Create, view, amend, and delete document stores and KV stores; manage field indices (up to 10 per store, each holding one value or a list of values) and embedding fields; view a semantic-search store's vector-index settings and change its search and maintenance settings (see [Vector-index settings](#vector-index-settings)). |
| **Documents** | Browse, get, put, and delete documents; range scans and prefix scans with pagination. |
| **Query** | Run predicate queries against field indices, including `CONTAINS`, `CONTAINS ANY` and `CONTAINS ALL` on list fields and `IS MISSING` on any indexed field, plus semantic search and filtered semantic search. |
| **Admin** | Six sub-tabs. **Storage**: server health, storage stats, WAL/LSM/value-log inspection, schema import. **Ops Metrics**: rates and latency over a chosen window (operations per second with p50/p95/p99, the embed queue, field-index changes, WAL fsyncs, bytes written, GC), uptime and restarts, for the engine or the selected store, refreshed every 10 s; then the engine-wide and per-store counters since startup, including the field-index write buffer. **Field Indexes**: builds, health and repair, waste, blob and row-map stats, reindex and drop. **Vector Indexes**: every vector store, and one store in detail, including whether a partition rebuild would help (see [Vector Indexes](#vector-indexes)). **Lifecycle**: the index jobs of the selected store (running and ended, with their progress and a Cancel button) or every store's running jobs, and the lifecycle audit log (see [Store lifecycle](#store-lifecycle)). **System Maintenance**: the server-wide actions — value-log GC, WAL GC, LSM compaction, field index checkpoint and clearing the query-embedding cache — each with what it does; they cover every namespace, whatever the sidebar selects. |

### Store lifecycle

Creating or dropping a store, and every operation that builds or removes an
index (add or drop an index, reindex-all and drop-all, turning semantic search
on or off, a vector reindex, a partition rebuild), runs in the background on
the server: the UI says it has started, waits for the store's state to change,
and says when it is done. A store that is not simply created shows its state in
the sidebar and the Schema tab: **creating**, **maintenance** (an index job is
running: it takes reads and writes, but cannot be dropped, so Delete Store is
disabled) or **deleting**. Admin → **Lifecycle** lists the store's jobs, with
progress and a Cancel button for those that can stop part-way (field builds,
semantic-search enables, vector reindexes, partition rebuilds before their
k-means ends), and the **lifecycle audit log**: every store's creation and
drop, every job's start, cancel and end, work a restart picked up, and anything
the server gave up on, newest first, kept for the server's
`[lifecycle] audit_retention_days` and readable after a store is gone. With no
store selected it shows every store's running jobs and the whole log.

**The sidebar picks the store everywhere.** The store selected in the sidebar is
the one every per-store section shows, including in Admin; nothing in Admin has a
store picker of its own. With no store selected (clear it with the × on the
selected entry), Admin shows its all-stores views. With one selected, Field Indexes
and Vector Indexes show only that store, or say it has no index of that kind. Under **System** (collapsed
by default) the sidebar also lists the engine's own namespaces: the embedding
queue, the query-embedding cache and the partition history. A system namespace
opens in Admin only; Schema, Documents and Query do not apply to it, and the
Field Indexes sub-tab and the System Maintenance → Field Index Checkpoint button
are greyed out because system namespaces have no field indexes.

---

## How it finds the API

The server has the console at `ui/`, beside the API's own paths `/stores` and `/admin`. The console therefore takes `ui/` off its own address, and what is left is the address of the API:

| Console | API |
|---|---|
| `http://localhost:8080/ui/` | `http://localhost:8080` |
| `http://localhost:8090/engine/ui/` | `http://localhost:8090/engine` |

The second row is a program that embeds minnal and serves its routes under a path of its own, here `/engine`. Such a program gets the console without any further work; the crate documentation in [`src/lib.rs`](../src/lib.rs) has an example.

The **API URL** field at the top can name another minnal server. The address is kept while you reload that browser tab, and a new tab opens on the console's own server again. A browser lets a page read from another server only if that server allows it with CORS headers. minnal does not send any, so this needs a proxy in front of the other server that adds them. It is simpler to open the other server's own console.

---

## Vector-index settings

A store with semantic search has a `vector_index` block in its schema. It holds
four groups of settings, all shown under **Schema → Vector Index Settings**:

| Group | Settings | Can change? |
|---|---|---|
| Embedding, chunking and code width | `embedding_model`, `embedding_dim`, `chunking.window_size`, `chunking.sliding_size`, `quantisation.pass1_bits` (1, 2 or 4) | Set when semantic search is enabled, then fixed |
| Quantisation | `pass2_bits`, `pass2_centre`, `rotation_seed` | Read-only; `rotation_seed` can be given at enable time |
| Search defaults | `max_probes` (postings, or clusters, each search reads: its nearest this many), `min_probes` (a floor for overrides), `first_pass_top_k`, `top_k`, `probe_strategy`, `probe_ceiling`, `filter_strategy`, `chunk_weight` (share of a result's final score that comes from its best-matching chunk, 0 to 1) | Any time; each search can also override them |
| Partition maintenance | `target_posting_size`, `reassign_range`, `merge_ratio`, `skip_uncertain_moves`, `split_*` | Any time; later splits and merges use them |

**Edit Search & Maintenance** changes the last two groups (it sends only the
values you changed). When you create a store with semantic search, or add a
vector index to an existing store, the form also takes the settings: pick the
model (from the server's allowed models), and leave any other field empty to use
the server's default. The server saves the filled-in values, so the schema always
shows what is in force. The model, dimension and chunking cannot be changed
later; to change them, drop the vector index and add it again.

**Export Schema** downloads the store's full schema, `vector_index` included, and
importing that file recreates the store with the same settings.

## Vector Indexes

Under **Admin → Vector Indexes**. With no store selected in the sidebar,
the tab lists every vector store (indexing progress, queue backlog, corrupt
entries skipped, and the rebuild verdict in a word — hover it for the reason)
with the queue totals and the browser for retried queue entries. **Open →** on a row
(or selecting the store in the sidebar) shows that store; *All vector stores*
goes back.

A store with semantic search keeps its vectors in **postings** (clusters) that
split and merge as data arrives. The store view answers one question above all:
**would rebuilding its partition help, and did the last one?**

- **Overview** — the rebuild verdict in one line, the store's embedding queue,
  indexing progress and corruption counters, its actions (reindex one document or
  all, retry exhausted entries, drop the vector index) and its queue entries.
- **Rebuild** — a plain-language verdict and the evidence behind it,
  plus the two actions:
  - *Recall check*: searches sampled real queries (from the query-embedding
    cache, so no embedding calls) twice, reading the store's `max_probes`
    nearest postings and reading every posting, and reports how much of the full read the normal
    search found (overlap@10 … @100).
  - *Rebuild*: re-fits the postings on everything stored. The verdict tells you
    to check again with the same seed afterwards, and compares the two.
  A store with no more postings than `max_probes` is read in full by every
  search and needs no rebuild; the verdict says so without a check.
- **Partition** — postings, entries, chunks, size percentiles against the split
  and merge limits (with a histogram), maintenance counters, corruption counters
  and the last rebuild.
- **Code metrics** — centre drift, foreign and zero-centre share, error band and
  the re-encode candidates, with what each means. Drift measures code precision
  and calls for re-embedding (vector reindex-all), never for a rebuild; a rebuild
  raises it.
- **Postings** — every posting, sortable, with its code metrics on request.
  Sorted by id, entries or chunks, a page reads only its own postings' codes.
  Sorted by drift, every posting's metrics come from the store's last
  code-metrics computation (the Code metrics tab), so paging reads nothing more;
  the page says when that computation ran. The **Centres** tab's code counts
  come from the same computation.
- **Probe trace** — type a query and a window of probes (say 1 to 256, or 300
  to 1,000) to watch a search's first pass walk the partition. Probes are
  numbered by distance from the query, 1 the nearest, and a window holds up to
  1,024 of them, so you can look anywhere in a large partition. The window's
  postings appear one at a time around the query in a d3 graph: link length is
  the posting's distance from the query, size its document count, colour its
  highest score. A chart below plots each probe's lowest and highest score, a
  line where the store's own search stops probing, and a line at the score of
  its last result. A red dot (and a red ring in the graph) marks a posting whose
  best document scores above that line but is not returned: the search missed
  it. **Top k** (default the store's `top_k`, up to 10,000) sets how many
  results that search returns, without changing the store's settings: a deeper
  search lowers the line, so you can see how far down the ranking the store's
  probes still reach. Click a posting for its details; click a document id to open it. The
  layout is computed once per trace, so stepping through a window stays
  immediate.
- **History** — recall checks and rebuilds as a timeline, with the change in
  overlap@10 between comparable checks (same seed, query source and `max_probes`).
- **Settings** — the store's `vector_index` settings beside the server's
  defaults (differences highlighted), and the server-wide `[semantic_search]`
  values.

Every label has a tooltip.

---

## Changing the console

The console is plain HTML, CSS and JavaScript, with no npm and no build step:

```
minnal_db_api/ui/
├── index.html             # The page: top bar, sidebar, tabs, modal, toasts
├── css/style.css          # Styles
├── img/logo.svg           # மின்னல் logo
└── js/
    ├── api.js             # Thin async wrapper over the REST API
    ├── app.js             # UI logic, rendering, event handling
    ├── lifecycle.js       # Store states, Admin → Lifecycle (jobs, audit log)
    ├── ops_history.js     # Admin → Ops Metrics: the rates and latency charts
    ├── probe_trace.js     # Admin → Vector Indexes → Probe trace (d3)
    ├── tab_guides.js      # The guide each tab can show
    ├── tooltips.js        # The tooltips of labels
    ├── vector_ops.js      # Admin → Vector Indexes
    ├── vector_settings.js # A store's vector-index settings: Schema tab, create and enable forms, edit
    └── vendor/d3.min.js   # d3 v7.9.0, included so that the console works offline
```

The files are compiled into the server, so a release build always has the console that belongs to it. A debug build reads them from this directory instead: run `cargo run -p minnal_db_api -- config/sample.toml`, edit a file and reload the page.

A new file needs a line in `FILES` in [`src/routes/ui.rs`](../src/routes/ui.rs), and a test fails until it has one. Addresses in the page must be relative (`js/app.js`, not `/js/app.js`), because another program may serve the console under a path.

---

## Troubleshooting

- **The badge says `unreachable`.** The server at the **API URL** does not answer. Check it with `curl http://localhost:8080/admin/storage/health`.
- **The browser console shows CORS errors.** The **API URL** names a server other than the one the page came from. Open that server's own `/ui/` instead.
- **Semantic search fails, and the rest works.** It needs the embedding service, by default at `http://localhost:8001`. See [Semantic search](../README.md#semantic-search-async-vector-indexing).
