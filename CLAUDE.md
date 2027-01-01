# Project: minnal

**minnal** (மின்னல்) means *lightning* in Tamil. It is a layered, embedded document database: an LSM + value-log KV engine at the bottom, RoaringBitmap field indexing and quantised ANN semantic search in the middle, and a JSON document store with a REST API on top.

**Keys.** Doc stores are keyed by `uuid` / `u64` / `u128` / `str`, KV stores by `str` / `int`. String keys of either kind are validated by `StrKey` (`minnal_db/src/doc_store/key.rs`) — non-empty and at most `MAX_STR_KEY_LEN` = **50 UTF-8 bytes**, enforced on write in the library so the REST API and bulk loader inherit it. `str`, `uuid` and `u128` doc stores take their field-index row IDs from the dense `RowMap`; only `u64` doc stores derive the row ID from the key. A string key is not injective into a fixed width, and random uuid / u128 keys would scatter rows one per bitmap container (measured: 33 MB for a two-value field over 250k uuid docs, against ~64 KB estimated with dense IDs). Note the storage bucket is hashed from the **first 8 key bytes only**, so string keys should vary early — see `minnal_db/CLAUDE.md` → *Sharding*.

**Schemas, catalog, lifecycle.** Only `SchemaStore` reads or writes a store's schema (rules: `minnal_db/src/doc_store/CLAUDE.md`); every namespace-registry change goes through `Database::update_registry` (`minnal_db/CLAUDE.md` → *System catalog*); one governor runs every create, drop and index job (`minnal_db/src/namespace_lifecycle/CLAUDE.md`). Read the matching file before changing any of these.

**Platform:** Linux and macOS only. The storage engine uses `pread`/`pwrite` and the server requires POSIX signals — Windows is not supported.

## Architecture (single crate, feature-gated layers)

`minnal_db` is **one publishable library crate**; the former `index`,
`semantic_search`, and `minnal_doc_store` crates are folded in as modules and
selected by cargo feature. `minnal_db_api` and `minnal_tools` are `publish = false`
crates on top. `minnal_db_api` is the server program and a small library: `router`
and `AppState`, for programs that embed `minnal_db` and serve the REST API themselves.
The web console is `minnal_db_api/ui` (plain HTML, CSS and JavaScript, no build step),
served at `ui/` beside the API's paths by `src/routes/ui.rs`. Other programs nest the
router under a path, so the console uses only relative addresses. A new file needs a
line in `FILES` there. Change the console in the same PR as the routes it uses.

```
minnal_db_api          ← Axum REST API (server binary + router library; enables doc-store + semantic-search)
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
- Writes are single-op only (`put`/`delete`/`merge`): there is no multi-op batch or transaction primitive, and each returns only once a WAL fsync covers it. The order of a multi-step write, and which writes skip the WAL, are load-bearing for crash safety: read `minnal_db/CLAUDE.md` → *Write durability and ordering* before changing a write path, the embed queue or a cleanup delete.
- User-facing scans are cursor-paginated, never unbounded: `minnal_db/CLAUDE.md` → *Scan / read API*.
- **Release every lock as early as possible** (user rule, 2026-11-15). A lock is held for memory work, never for I/O it can avoid: everyone queued behind it pays for whatever its holder does. Do I/O before taking it or after releasing it, and bound the work one hold covers (value-log GC re-points one batch per hold of the bucket lock, not a whole segment; a write's field-index spill runs after the lock). Where a lock must cover I/O, say so where it is taken and why it is bounded. See `minnal_db/CLAUDE.md` → *Concurrency & correctness invariants* for the engine's locks and their known exceptions.
- **Keep the write path to what durability and order need, and move everything else off it** (user rule, 2026-11-15, alongside the lock rule above). A write does only what makes it durable (the WAL fsync), ordered (its version, decided under its bucket lock) and readable by key (the value-log append and the memtable insert), and returns. Work derived from it (field indexes, the vector index, statistics, gap reports) is queued in that order and applied by a background worker, as the vector index already is: queries on derived structures may lag writes, and that lag is never hidden: each worker reports its queue depth, its oldest pending change's age and its rate in the metrics, and the web console shows them. Anything left on the write path says, where it is done, why it cannot wait.
- Run `cargo clippy` before committing

## Writing docs

Before writing or editing any reader-facing doc (READMEs, QUICKSTARTs, `benchmark.md`, architecture docs, reports, charts, diagrams), load the `writing-docs` skill (`.claude/skills/writing-docs/SKILL.md`) and follow it.

## Dependencies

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

What the key knobs do and why their defaults were chosen: `minnal_db/src/config_file/CLAUDE.md`.

## Semantic search

Two-pass ANN search over RaBitQ codes; needs an external embedding service (default `http://localhost:8001`). Each namespace owns its vector-index settings in its schema. There is deliberately no entry budget and no centroid file. Read `minnal_db/src/semantic_search/CLAUDE.md` before changing search, indexing or partitions.
