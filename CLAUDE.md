# Project: minnal

**minnal** (மின்னல்) means *lightning* in Tamil. It is a layered, embedded document database: an LSM + value-log KV engine at the bottom, RoaringBitmap field indexing and quantised ANN semantic search in the middle, and a JSON document store with a REST API on top.

**Keys.** Doc stores are keyed by `uuid` / `u64` / `u128` / `str`, KV stores by `str` / `int`. String keys of either kind are validated by `StrKey` (`minnal_db/src/doc_store/key.rs`) — non-empty and at most `MAX_STR_KEY_LEN` = **50 UTF-8 bytes**, enforced on write in the library so the REST API and bulk loader inherit it. `str`, `uuid` and `u128` doc stores take their field-index row IDs from the dense `RowMap`; only `u64` doc stores derive the row ID from the key. A string key is not injective into a fixed width, and random uuid / u128 keys would scatter rows one per bitmap container (measured: 33 MB for a two-value field over 250k uuid docs, against ~64 KB estimated with dense IDs). Note the storage bucket is hashed from the **first 8 key bytes only**, so string keys should vary early — see `minnal_db/CLAUDE.md` → *Sharding*.

**Schemas.** Every store's schema lives in the system namespace `system_schema` (key = store name, value = schema JSON), owned by one module, `minnal_db/src/doc_store/schema/store.rs` (`SchemaStore`); nothing else reads or writes it, and there is no schema directory (the server's `[storage]` rejects a `schema_dir` key). `DocStore::open` creates the namespace and loads every schema into an in-memory map; all reads come from that map (no I/O on a request), and each entry also holds the store's resolved vector-index settings. Writes are write-through under one writer mutex: persist (a WAL-backed put/delete, durable on return), then swap the map entry under its write lock — so the cache is always what is on disk, in write order, and read-modify-writes (`update_doc` / `update_kv`) cannot lose a concurrent amendment (`concurrent_amendments_to_one_store_all_land` fails without the mutex). The mutex is a `parking_lot` lock never held across `.await`: an amendment that needs async work first (seeding a partition, idempotent) does it, then applies the change to the current schema inside `update_doc`. A store's record also holds its lifecycle state, and it is written **first** on create (state `creating`, which reserves the name) and removed **last** on drop: removed first, a re-create of the same name could reopen the old namespace (`db.namespace` is get-or-create) with its documents. Store names `system` and `system_*` are rejected by `validate_store_name`. The API server has no schema cache of its own; it reads `DocStore::schema` / `schemas`.

**Catalog.** The engine's own list of namespaces is a namespace: `system_catalog` (fixed name and id 2) holds every namespace's id, bucket count and TTL settings (`ns/{name}`), every field index's id, type and `dropped` flag (`field/{ns_id}/{name}`), and one counter (`next_id`, from 1024) that hands out namespace and field ids alike. There is no registry file and no `config.json`. At open its WAL records are replayed **first**, the registry is loaded from it, then the other stores open and recover. Every registry change goes through `Database::update_registry` (change a copy, write the records WAL-backed, then swap). Design: `minnal_db/docs/System-Catalog-Design.md`; rules in `minnal_db/CLAUDE.md` → *System catalog*.

**Lifecycle.** A store moves `creating` → `created` ⇄ `index_maintenance` → `deleting` → gone; requests are gated on the state alone. One supervised governor per `DocStore`, started when it opens (an embedded doc store opens and runs exactly as the API server's: `DocStore::builder(path)…open()` starts every worker and the governor), runs every create, drop and **index job** (field build or drop, reindex-all, vector enable / cleanup / reindex, partition rebuild) in the background, and a restart resumes whatever was left; jobs are recorded in `system_namespace_maintenance` and every lifecycle event in the audit log `system_lifecycle_audit`. The REST routes for all of these answer 202. Design and rules: `minnal_db/docs/Namespace-Lifecycle.md`; agent notes in `minnal_db/CLAUDE.md` → *Namespaces*.

**Platform:** Linux and macOS only. The storage engine uses `pread`/`pwrite` and the server requires POSIX signals — Windows is not supported.

## Architecture (single crate, feature-gated layers)

`minnal_db` is **one publishable library crate**; the former `index`,
`semantic_search`, and `minnal_doc_store` crates are folded in as modules and
selected by cargo feature. `minnal_db_api` and `minnal_tools` are `publish = false`
binary crates on top.

```
minnal_db_api          ← Axum REST API server (binary; enables doc-store + semantic-search)
minnal_tools           ← standalone bulk-loader binary
minnal_db  (library, features: kv-store [default], doc-store, semantic-search)
    src/db/ src/kv_store/ src/storage/   ← LSM + value-log KV engine (WiscKey-style)   [always]
    src/field_index/      ← RoaringBitmap field indices + predicate evaluator   [always, part of kv-store]
    src/semantic_search/  ← IVF clustering, RaBitQ quantisation, ANN search, and vector_kv/: the vector↔KV bridge (DbVectorStore, upsert/delete, embed queue, qemb cache)   #[cfg(semantic-search)]
    src/doc_store/        ← JSON schema, doc lifecycle, KV store lifecycle, index builders   #[cfg(doc-store)]
```

When changing behaviour, edit the lowest layer/module that owns it. Don't reach across modules.

## Features (2×2: storage layer × semantic search)

| Features | Capability | Vector deps (reqwest/simsimd/rayon/futures) |
|---|---|:---:|
| `kv-store` (default) | KV engine + field indexing | ❌ |
| `kv-store` + `semantic-search` | + vector search on raw namespaces (`vector_kv`) | ✅ |
| `doc-store` | JSON documents + field queries | ❌ |
| `doc-store` + `semantic-search` | full: docs + embed-on-write + vector search | ✅ |

`doc-store` and `semantic-search` are **orthogonal**; field indexing is always in
the base. With `doc-store` but not `semantic-search`, a semantic-search store is
rejected at runtime (`DocStoreError::SemanticSearchNotCompiled`). Greenfield —
make new behaviour the default; no migration tooling.

## Build & test

```sh
cargo build                                              # default (kv-store)
cargo build --all-features                               # everything
cargo test --workspace --all-features                    # full suite
cargo test -p minnal_db --no-default-features --features doc-store   # one feature set
cargo bench -p minnal_db                                 # criterion (HTML in target/criterion/)
cargo clippy --workspace --all-targets -- -D warnings    # lint before committing
cargo fmt --check                                        # format check
```

On Linux (WSL included), test binaries run with `TMPDIR=/dev/shm`, through the runner `.cargo/test-runner.sh`: the suite spends most of its time in fsync on a real disk (about 190 s on tmpfs; one test alone took 2,006 s on disk), and peaks near 0.85 GiB of tmpfs. It stays on the normal temporary directory if `TMPDIR` is already set or `/dev/shm` is under 1 GiB, and never applies to `cargo run` or `cargo bench`. **Set `TMPDIR` to a real-disk path (`TMPDIR=/var/tmp cargo test ...`) for anything that measures fsync or write cost, including `#[ignore]`d measurement tests, and before merging durability changes**: tmpfs has no real fsync cost. macOS has no such runner, so its tests run on disk, one at a time.

When touching feature-gated code, verify each combo compiles: default / `--features doc-store` / `--features semantic-search` / `--all-features` (clippy `-D warnings` must be clean in all). Speed benchmarks live in `minnal_db/benches/`, search-quality evaluations in `minnal_db/src/semantic_search/eval/` (`#[ignore]`d tests that need crate internals); `bench_distance_estimation` needs `--features semantic-search`.

## Project structure (minnal_db)

```
src/lib.rs             — public API surface (re-exports; feature-gated)
src/error.rs           — `KVError`, the engine's error type
src/layout.rs          — the one place that knows the on-disk directory layout
src/storage/           — the LSM tree (lsm/) and the value log (value_log/)
src/kv_store/          — one namespace's LSM tree, value log and live field indexes; sits below db and does not import it
src/namespace/         — every namespace's id, bucket count, TTL settings and field indexes: `registry` (in memory), `schema` (one namespace's fields), `catalog` (how they are kept in the `system_catalog` namespace), `id` (`NamespaceId`, u64), `options` (`NamespaceOptions`: how one is created, its bucket count and TTL)
src/namespace_lifecycle/ — a namespace's lifecycle: `NamespaceState` (creating / created / index_maintenance / deleting), the supervised governor that runs every creation, drop and index job, `jobs/` (job keys, records, the conflict table and the `Jobs` registry) and the maintenance records in `system_namespace_maintenance`; generic over `LifecycleHost`, which the doc store implements (`doc_store/lifecycle/host.rs`)   #[cfg(doc-store)]
src/field_index/       — RoaringBitmap field indexes, the row map and the predicate language (always compiled)
src/db/                — the engine: facade/ (`AsyncDb` and `AsyncNamespace`, the public entry points; `Db`, the crate-internal synchronous engine handle `AsyncDb` wraps; `typed.rs`, the rkyv layer of the typed methods), database/ (the coordinator; tests/ holds its tests, one file per topic), namespace/ (`namespace_ops`: create, look up and remove a namespace), config/, wal/ (both logs, on `segmented_log.rs`), indexing/ (field-index upkeep, health, queries), workers/ (the engine's background workers)
src/metrics/           — every runtime metric: `engine` (the engine's counters, per namespace, one macro list giving each a stored id), `histogram` (latency buckets), `catalog` (operation, gauge and other counter ids), `operations` (per-store count, errors and latency of each doc-store operation), `vector_corruption`, `sample` / `series` (the stored samples and the rates read from them) and `recorder` (samples every scope into `system_metrics`, generic over `MetricsHost`, which the doc store implements in `doc_store/metrics.rs`); bottom layer, imports nothing above `support`
src/support/           — SIMD helpers and shared utilities (incl. test_db_config)
src/defaults.rs        — every configurable setting's default, one constant per config key (imports nothing, so any layer may use it)
src/config_file/       — the config file: its tables (`engine`, `lifecycle`, `metrics`, `semantic_search`) and the one mapping from them to each part's configuration
src/vector_index/      — each store's vector-index settings (`vector_settings`), in its schema with or without semantic search   #[cfg(doc-store)]
src/semantic_search/   — folded ANN module, incl. vector_kv/ (vector↔KV storage bridge), partition_admin.rs, context.rs and workers/ (with doc-store; they reach the stores above through `WorkerHost`)   #[cfg(semantic-search)]
src/doc_store/         — JSON document stores and typed KV stores: schema/, indexing/ (the field_build, field_drop and reindex_all job bodies and their progress), lifecycle/ (incl. jobs.rs: starting, running, listing and cancelling index jobs), vector/ (each store's vector index: admin and lifecycle), queries   #[cfg(doc-store)]
tests/                 — integration tests only; unit tests live beside their module (inline, or in its own tests.rs or tests/)
```

## Code organisation

The source tree should read like a table of contents: a reader new to the code
finds where something lives from file and folder names alone.

- **Name modules for what they do.** One responsibility per file; a folder for a
  concept with several parts, named for the concept (`kv_store/`, `namespace/`,
  `db/wal/`), and files named for their role in it (`recovery.rs`,
  `reindex_all.rs`, `running.rs`), not for their type (`utils.rs`, `helpers.rs`,
  `misc.rs`). Every module starts with a `//!` comment saying what lives there.
- **Keep files small: at most 800 lines, tests included.** When an inline test
  module passes about 400 lines, move it to its own `tests.rs`, or a `tests/`
  folder with one file per topic (`db/database/tests/`). A change that takes a
  file past the limit splits it in that change, by responsibility, with the moves
  in a commit of their own so the review sees no behaviour change mixed in.
- **New code follows this from the start**, in every crate. Files already over
  the limit (`semantic_search/service/mod.rs` and about twenty others) are split when they are next changed substantially, not all at
  once.
- **Keep layering visible in the tree:** a lower module never imports a higher
  one (`kv_store` does not import `db`; `db` does not import `doc_store` or
  `semantic_search`; `namespace_lifecycle` sits above `db` and below
  `doc_store`, and does not import it), and each folder holds one layer.

## Code conventions

- Use `thiserror` for all error types (library code and public APIs)
- All public APIs must have doc comments
- Prefer `impl Trait` over `Box<dyn Trait>` where possible
- Use `rkyv` for zero-copy serialisation of stored values (re-exported as `minnal_db::rkyv_derives`)
- Use `parking_lot` primitives (`RwLock`, `Mutex`) — not `std::sync`
- `AsyncDb` and its `AsyncNamespace` handles are the only public entry points; there is no synchronous API (user decision 2026-11-09: the sync `Db` could run no background workers, since they are tokio tasks). `Db` survives as the crate-internal engine handle `AsyncDb` wraps; the benches reach it through the hidden, non-default `bench-internals` feature (`minnal_db::bench_internals`, turned on for tests and benches by `minnal_db`'s dev-dependency on itself), so their engine numbers carry no blocking-pool hop — never document it or use it outside benches. `Database`, `KVStore` and the like are internal too.
- Writes are single-op only (`put`/`delete`/`merge`, each its own WAL transaction, returning only once a WAL fsync covers it; concurrent writes share fsyncs — group commit, `minnal_db/docs/Main-WAL-Rework-Design.md`). `merge(key, operand, closure)` is a read-modify-write made indivisible by a striped per-key lock that sits above the WAL lock — a **single-key** atomicity guarantee, not a transaction; its WAL record is the resolved `Upsert`/`Delete`, so replay is unchanged. There is no multi-op batch/transaction primitive — secondary structures (field index, vector index) are derived and reconstructable, so cross-namespace writes are ordered single ops, ordered so a crash between them leaves something recovery can finish, rather than committed atomically. The doc store **queues the embed marker first, then writes the document**, marking the document as being written meanwhile (`InFlightWrites`, a non-blocking set; nothing waits on it); the vector worker skips a document with a write in progress and otherwise compares the entry with the document and rewrites a mismatch (a write a crash cut short, or a stale reindex entry). A per-document lock did this first and was dropped for blocking writes (user decision 2026-10-26). So the queue alone lists every document whose vectors may be stale, and there is **no reconciliation scan** of the documents (removed 2026-10-26: on a large corpus it never finished and logged an ERROR at shutdown; the `POST /admin/indices/vector/reconcile` endpoint went with it). **Exception:** the quantised vector-index payloads (`{ns}_sparse_vector`, `{ns}_dense_vector`) skip the main WAL: they are logged in the separate **vector index WAL** (`put_logged`, one per database, `minnal_db/src/db/wal/vector_index_wal/mod.rs`) since they are bulky and re-embeddable, and the worker completes a queue entry only after one fsync of that log makes its batch durable (`make_vector_writes_durable`); after a crash, unretired records replay per namespace (`minnal_db/src/semantic_search/docs/Vector-Index-WAL-Design.md`). The worker's write of the document's meta (`{ns}_sparse_vector_meta`) is WAL-backed: it must list every chunk key that can be on disk. The worker's and document deletes' cleanup **deletes** stay WAL-backed (a lost delete would orphan an index entry, which nothing heals). Partition maintenance logs all its per-document writes (meta changes, copies, key deletes via `delete_logged`) in the vector index WAL with one sync per batch: a flush syncs that log before writing L0 files, so what survives a crash is a prefix of it across namespaces, and maintenance's journal redoes any unfinished step. The metrics history (`system_metrics`, TTL `[metrics] retention_hours`) is written no-WAL by the metrics recorder, one sample per scope per `sample_interval_secs`: best-effort, a crash loses at most what the compaction worker had not yet flushed (about a minute). The system-wide query-embedding cache (`system_qemb_cache`) populates no-WAL (`put_no_wal`) since it is TTL-bounded and fully regenerable, and the embed queue's completions skip the WAL too (`merge_no_wal`, the no-WAL `merge`; a lost one only re-embeds the document), but the admin clear (`DELETE /admin/indices/vector/query-cache`) deletes **WAL-backed** — cached entries are periodically flushed to disk, so a lost clear tombstone would resurrect cleared entries after a crash. See `minnal_db/src/semantic_search/CLAUDE.md` → *Durability split*. Both logs are one segmented-log format (`minnal_db/src/db/wal/segmented_log.rs`); their design and rules are in `minnal_db/docs/WAL-Architecture.md`.
- Multi-key reads come in **unbounded** (`scan_prefix` / `range` — whole result set in memory; crate-internal on the facade since 2026-11-28, user decision: `AsyncNamespace::scan_prefix` is `pub(crate)` and `keys` test-only, and the `AsyncDb` forms, `AsyncNamespace::iter` / `range` and every `_typed` scan were deleted) and **bounded cursor-paginated** (`scan_page_batch` / facade `scan(cursor, end, limit)` → `next_cursor`) forms. User-facing scan/range endpoints (doc `GET /stores/{ns}/docs[ /prefix]`, KV `GET /stores/{ns}/kv[ /prefix]`) are cursor-paginated: they take `cursor` + `limit` and return `{results, next_cursor}` (no `total`/`page_no`), so each page resolves only its own values. The cursor is opaque raw key bytes (hex-encoded at the REST boundary). See `minnal_db/CLAUDE.md` → *Scan / read API* for the memory profile and the pointer-resolution invariant.
- **Release every lock as early as possible** (user rule, 2026-11-15). A lock is held for memory work, never for I/O it can avoid: everyone queued behind it pays for whatever its holder does. Do I/O before taking it or after releasing it, and bound the work one hold covers (value-log GC re-points one batch per hold of the bucket lock, not a whole segment; a write's field-index spill runs after the lock). Where a lock must cover I/O, say so where it is taken and why it is bounded. See `minnal_db/CLAUDE.md` → *Concurrency & correctness invariants* for the engine's locks and their known exceptions.
- **Keep the write path to what durability and order need, and move everything else off it** (user rule, 2026-11-15, alongside the lock rule above). A write does only what makes it durable (the WAL fsync), ordered (its version, decided under its bucket lock) and readable by key (the value-log append and the memtable insert), and returns. Work derived from it (field indexes, the vector index, statistics, gap reports) is queued in that order and applied by a background worker, as the vector index already is: queries on derived structures may lag writes, and that lag is never hidden: each worker reports its queue depth, its oldest pending change's age and its rate in the metrics, and minnal_ui shows them. Anything left on the write path says, where it is done, why it cannot wait.
- Run `cargo clippy` before committing

## Writing docs

Applies to every reader-facing doc: the READMEs, QUICKSTARTs, `benchmark.md`,
the architecture docs and reports. (These `CLAUDE.md` files are agent notes and
may keep the "why it changed" history that stops a regression.)

- **Write for someone new to the project, or the author after a month away.**
  Lead with what the reader needs; define a term before using it (`benchmark.md`
  has a *Terms used here* list); prefer plain words to internal identifiers.
- **Start from the context and build up; write prose, not notes** (user rule,
  2026-11-29). A section opens with the problem it solves and why it is hard,
  then introduces ideas in the order they depend on each other: each term
  defined where it is first needed, the ordinary case before the exceptions,
  the mechanism before the measurements, trade-off tables and edge cases. Write
  full sentences in short paragraphs, one idea each. A paragraph that strings
  several mechanisms together (`a; b; c, so d`) is notes: split it, or make it a
  list or numbered steps. The test: a newcomer reading top to bottom, once, can
  explain how it works before reaching the numbers.
- **Every diagram gets a guide beside it** (user rule, 2026-11-29): what it
  models and how the model differs from the real thing (dimensions, limits,
  scale), how to read each panel, mark and counter, and, for an animation, what
  happens at each step and why, in the order it plays and numbered as it plays.
  Update the guide whenever the diagram's script changes.
- **No history.** No "used to", "previously", "the previous run", "since commit
  X", dated fix notes, or old-versus-new numbers. State how it works now and why.
  A commit hash or date is fine only as provenance for a measurement.
- **Check facts against the code before keeping them.** `minnal_db/QUICKSTART.md`'s code
  examples are compiled by a doctest (`QuickstartExamples` in `lib.rs`, only under
  `--all-features`; fragments carry their setup on hidden `# ` lines). Run the root docs'
  code examples in a scratch crate, and REST examples (against a
  scratch server on another port). Stale claims are the common failure, not style.
- **Drop what does not answer a reader's question.** A chart that repeats a
  table, shows several equal bars, or compares against code that no longer
  exists goes.
- **Charts** (`minnal_db/docs/benchmarks/tools/charts.json`, rendered by
  `plot.py`): plain titles and bar labels, colour for the compared category with
  the same colour meaning the same thing on every chart, a value on each bar.
- **Animated diagrams** (`minnal_db/docs/*.svg`): `wal-lifecycle`,
  `vlog-segments`, `ivf-split-merge` and `ivf-rebuild` are generated by `minnal_db/docs/diagrams/*.py` from a small
  model of the real rules; change the model and regenerate, never hand-edit the
  SVG. Review any diagram frame by frame (headless Chrome, SMIL
  `setCurrentTime`) before committing.
- **Review the whole diff cold, as a third party, before pushing.** If a
  sentence or a diagram does not make sense to a first-time reader, change it.

## Dependencies (notable)

| Crate | Used for |
|---|---|
| `tokio` (multi-thread) | Async runtime throughout |
| `rkyv` | Zero-copy serialisation of values and index entries |
| `serde` + `serde_json` | Config, doc-store JSON, REST payloads |
| `parking_lot` | All internal locks |
| `mm3h` | MurmurHash3 for default row-ID derivation |
| `memmap2` | Memory-mapped SSTable reads in `field_index/` |
| `axum` | REST API in `minnal_db_api/` |
| `simsimd` | SIMD distance computations in `semantic_search/` |
| `rayon` | Parallel index build in `semantic_search/` |

Do not add new dependencies without discussion.

## Configuration

`minnal_db` is a library crate (embed it and build a `DbConfig` in code, or read
a config file with `ConfigFile`). **One parser, one set of defaults:**
`minnal_db/src/config_file/` is the only code that reads the config file and the
only mapping from its keys to `DbConfig`, `LifecycleConfig`, `VectorIndexConfig`
and the semantic-search context (`DocStoreBuilder::config_file` applies them all);
the API server adds only `[api]` and `[logging]`, and the benches and
`AsyncDb::open_with_config_file` use the same parser. Every table rejects unknown
keys. Every default is a constant in `minnal_db/src/defaults.rs` (one submodule
per table, one constant per key); `Default` impls and the parser read it, and
nothing else defines a default. A new key needs: a constant there, a field in its
section, a line in its mapping, a row in `minnal_db_api/src/config_report.rs` and
an entry in `config/sample.toml`. The tests in `config_file/tests.rs` destructure
every config struct without `..`, so a new field fails to compile until it is
mapped and tested, and `the_sample_config_is_the_default_config` keeps the sample
equal to the defaults. The API server binary accepts a TOML config file:

```sh
# Full API server
minnal_db_api /path/to/config.toml
# or via env
MINNAL_CONFIG_FILE=/path/to/config.toml minnal_db_api
```

Reference config:
- `config/sample.toml` — full API server config (covers all KV engine options plus `[api]`, `[logging]`, `[semantic_search]`)

Key knobs: `sharding.num_buckets` (default 8; the bucket count of a new namespace — each keeps the count it was created with, and the engine's small system namespaces have one), `value_log.segment_size_bytes` (value-log segment size, default 256 MiB — GC's unit of work; NOT fixed at creation), `thresholds.segment_gc_threshold` (which segments GC rewrites; keep below the bucket trigger), `sync.records_per_sync` (value-log fsync cadence — every write still returns only once a WAL fsync covers it), `sync.commit_delay_us` (main-WAL commit delay: a round's leader waits this long for more writers, only when others are already waiting; default 0, chosen by measurement), `scheduled_tasks.index_apply_delay_ms` (how long the field-index worker waits after a write wakes it, so a burst is applied in one pass; default 20, chosen by measurement; also about how long field queries lag writes), `thresholds.value_log_waste_threshold` (GC trigger), `thresholds.index_overlay_soft_bytes` / `index_overlay_hard_bytes` (memory for field-index write buffers, shared by all fields of a database, default 32 / 64 MiB: soft requests a checkpoint, hard makes the writer spill its field), `thresholds.index_blob_waste_threshold` (field-index bitmap compaction trigger at checkpoint; dead space comes from old bitmap copies left by each spill), `thresholds.max_pinned_wal_segments` (backstop on WAL held by the index-replay watermark, default 32; exceeding it knowingly strands part of a field index), `recovery.fail_log_dir` (where fail-log JSON files are written; defaults to `<db_path>/fail_logs`).

## Semantic search

`semantic_search` uses a **two-pass ANN search** with dual RaBitQ quantisation:
- **Pass 1 (sparse)** — **document** chunk embeddings (sentence sliding windows) quantised to the namespace's Pass-1 width — `pass1_bits` 1, 2 or 4 bits per dimension (default 1; `1` is `SingleBit`, `2`/`4` are `BitPlanes`), chosen when semantic search is enabled and fixed after (`minnal_db/src/semantic_search/docs/Pass1-Latency-And-Code-Width-Design.md` → *Part B*) — stored in `{ns}_sparse_vector`, prefix-scanned by IVF cluster for fast candidate selection. Scored with **ColBERT MaxSim** `S(q,d) = Σ_i max_j ⟨q_i, d_j⟩`. The query is **not chunked**: one whole-query embedding is both the Pass-1 vector and Pass 2's dense vector, so in production `S(q,d) = max_j ⟨q, d_j⟩` (best-matching chunk). Chunked queries were measured worse and far costlier (`minnal_db/src/semantic_search/docs/query-embedding-report.md`).
- **Pass 2 (dense)** — multi-bit whole-doc embeddings stored in `{ns}_dense_vector`, fetched by `doc_id` for high-precision re-ranking.

Requires an **external embedding service** (default: `http://localhost:8001`). Vector search will not work without it. The service can load several models (the companion one serves `gemma` and `qwen`), so minnal names the model on every request. **Each namespace owns its vector-index settings** in its schema's `vector_index` (design doc M2a, `minnal_db/src/vector_index/vector_settings.rs`): `embedding_model` (default gemma) and `embedding_dim` (768), document chunking `window_size` / `sliding_size` (4 / 2) and the Pass-1 width `pass1_bits` (1 / 2 / 4, default 1) — these four fixed once set — a read-only Pass-2 width (8 bits) and Pass-2 centre (`"zero"`: whole-document codes depend on no partition centre), and search defaults `min_probes` / `max_probes` / `first_pass_top_k` / `top_k` / `probe_strategy` / `probe_ceiling` / `filter_strategy` (1 / 256 / 1000 / 100 / adaptive / 4096 / auto, changeable, overridable per request; Pass 1 reads the `max_probes` nearest postings, or every posting of a namespace with fewer — `min_probes` is only a floor for overrides — and under `adaptive` reads on in waves until it has `first_pass_top_k` documents, matching ones with a predicate, or `probe_ceiling` postings; a filtered search under `auto` scores every match instead when that is estimated cheaper, before or between waves: `minnal_db/src/semantic_search/CLAUDE.md`). There is deliberately **no entry budget**: an entry count was not an intuitive knob, and postings are size-bounded by split and merge, so a posting count bounds Pass 1's cost (user decision 2026-10-19). The server config keeps only the service URL, timeouts, cache TTL and an optional `supported_models` allow-list (empty: any model the service serves, checked by probing it when a namespace enables semantic search). **No centroid file exists** (M4): a namespace starts with one root posting in its own `{ns}_ivf_centres` / `{ns}_ivf_postings` and grows its partition by splitting, reassigning and merging (M3, `ivf_split`); `POST /admin/indices/{ns}/vector/rebuild` re-clusters it from its Pass-1 codes (k-means, no embedding calls, `minnal_db/src/semantic_search/ivf_split/rebuild.rs`). Known limitation: centres are append-only and never collected (codes keep their centre); collection during a rebuild is designed but deferred (FR-008) — see `minnal_db/src/semantic_search/CLAUDE.md` before changing centres. See `minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md` for the full design.
