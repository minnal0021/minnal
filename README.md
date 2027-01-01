# minnal

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**minnal** (மின்னல்) means *lightning* in Tamil.

Minnal is a layered document database written in Rust. It combines a high-performance LSM + value-log key-value engine with a JSON document layer, RoaringBitmap field indexing, and quantised approximate nearest-neighbour semantic search.

It works in **two ways**, from the same engine:

- **Embedded** — add the `minnal_db` crate to your Rust application and call the API in-process, with no server or network hop. Capabilities are opt-in via cargo features (`kv-store` default, `doc-store`, `semantic-search`). See the **[Embedded Quickstart](minnal_db/QUICKSTART.md)**.
- **Server (REST)** — run `minnal_db_api` to expose the same stores over an HTTP REST API for any client or language. See **[minnal_db_api](minnal_db_api/README.md)**.

For a hands-on server walkthrough — build, bulk-load, and every endpoint — see the **[Quickstart & Usage Guide](QUICKSTART.md)**.

> **Platform support:** Linux and macOS only. Windows is not supported — the storage engine relies on Unix positional I/O (`pread`/`pwrite`) and the server requires POSIX signals.
>
> **Open files:** the engine keeps many files open while it runs: each namespace holds two files per storage bucket, even when empty. The engine's small system namespaces have one bucket each; a store and the namespaces its writes and searches use have the default 8 (16 files each). A fresh API server holds about 60 descriptors, a document store adds 16, plus 4 per field index (and 3 for the row map of a store whose keys are not u64), and a semantic store about 70. With a few stores that passes the default per-process limit on macOS (256). So the first database a process opens raises the process's *soft* open-file limit to its hard limit (on macOS, to the kernel's per-process maximum, `kern.maxfilesperproc`), and logs the change. If the hard limit itself is low, raise it before starting (`ulimit -Hn`, or the service manager's setting).

> **Web console:** the server also serves a console for the browser, at `http://localhost:8080/ui/`: manage stores, browse and edit documents, run queries and watch the server. There is nothing else to install or start. See **[its guide](minnal_db_api/ui/README.md)**.

> **Companion embedding service:** [minnal0021/embedding_service](https://github.com/minnal0021/embedding_service) serves the **gemma** (EmbeddingGemma-300M) and **qwen** (Qwen3-Embedding-8B) embedding models over HTTP — the external dependency semantic search needs. Run it to get started with the minnal doc store's semantic search, point `semantic_search.embedding_service_url` at it (default `http://localhost:8001`). Each store picks its model in its schema (`vector_index.embedding_model`, default `gemma`).

---

## Table of Contents

- [Overview](#overview)
- [Concepts Primer](#concepts-primer)
- [Architecture](#architecture)
  - [Layer 1 — KV Engine (`kv-store`, always on)](#layer-1--kv-engine-kv-store-always-on)
  - [Layer 2 — Field Indexing (RoaringBitmap, part of `kv-store`)](#layer-2--field-indexing-roaringbitmap-part-of-kv-store)
  - [Layer 3 — Semantic Search (Vector Quantisation + ANN, `semantic-search`)](#layer-3--semantic-search-vector-quantisation--ann-semantic-search)
  - [Layer 4 — Document Store + KV Store (`doc-store`)](#layer-4--document-store--kv-store-doc-store)
  - [Layer 5 — REST API (`minnal_db_api`)](#layer-5--rest-api-minnal_db_api)
- [Salient Features](#salient-features)
- [Quickstart & Usage](#quickstart--usage)
- [Repository Structure](#repository-structure)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

Minnal is designed for use cases that need fast key-value storage, structured predicate queries on JSON fields, *and* semantic (embedding-based) similarity search — in a single embedded process. The only piece that lives outside the process is the embedding service, and only when semantic search is enabled — it generates the vector embeddings for documents (at index time) and for queries (at search time) that semantic search relies on. Everything else — quantisation, indexing, and the ANN search itself — runs in-process.

Everything below the REST boundary is a **single crate, `minnal_db`**, whose
capabilities are selected with cargo features — the KV engine and field indexing
are always present; the JSON document store and semantic search are opt-in:

| Layer (feature) | Role |
|---|---|
| KV engine + field indexing (`kv-store`, default) | LSM + value-log store, namespaces, TTL; RoaringBitmap field indices + predicate evaluator |
| Semantic search (`semantic-search`) | IVF clustering, RaBitQ quantisation, two-pass ANN — usable on raw KV or documents |
| Document store (`doc-store`) | JSON schema, document lifecycle, background index builders |
| `minnal_db_api` (separate binary crate) | Axum HTTP server exposing all of the above over REST |

The **only** component outside the process is the embedding service, and only
when `semantic-search` is enabled. For **embedded** use, add `minnal_db` and call
it in-process; the **server** simply wraps the same crate. Each namespace
maintains its own KV storage, field indices, and a companion vector store for
quantised embeddings.

---

## Concepts Primer

The sections below assume some familiarity with a handful of database-internals
terms. If you already know them, skip ahead to [Architecture](#architecture);
otherwise, here's the short version of each:

| Term | In one sentence |
|---|---|
| **LSM tree** (Log-Structured Merge tree) | An on-disk index tuned for fast writes: new data lands in a small in-memory buffer first and is merged into sorted files on disk later, in the background, instead of updating records in place. |
| **WiscKey** | An LSM variant used here: store only keys (plus a pointer) in the LSM tree, and put the bulky values in a separate append-only log, so compacting the tree never has to rewrite large values. |
| **IVF** (Inverted File index) | A way to make similarity search fast: pre-group all vectors into clusters by proximity, so a query only has to compare against the handful of clusters nearest to it instead of every stored vector. |
| **ANN** (Approximate Nearest Neighbour search) | Finding the vectors most similar to a query vector without an exhaustive, exact comparison against every stored vector — trading a small amount of accuracy for a large speed-up. |
| **RaBitQ** | A technique for compressing ("quantising") a high-precision vector into a compact bit string, with a mathematical bound on how far the compressed version's similarity score can drift from the true one. |
| **RoaringBitmap** | A compressed representation of a set of integers. Used here to record "which documents have field `X = Y`", so that combining several such conditions with AND/OR/NOT is both fast and memory-efficient. |

---

## Architecture

Minnal is built as layers, each adding a capability over the one below — a raw
key-value engine at the bottom, then structured indexing, vector search, a
document model, and finally an HTTP interface. All the library layers live in a
**single crate, `minnal_db`**, selected with cargo features (`kv-store` default,
`doc-store`, `semantic-search`); the REST server (`minnal_db_api`) is a thin
binary crate on top. Reading the layers in order is the fastest way to
understand how a single REST request ends up touching the LSM tree at the bottom.

### Layer 1 — KV Engine (`kv-store`, always on)

At the foundation sits `minnal_db`, an embedded, multi-namespace key-value store built on the **WiscKey** key-value separation principle: keys (with value-log pointers) live in a small LSM tree, while values live in a separate append-only sharded value log. This dramatically reduces compaction write-amplification — the LSM tree stays small and cheap to rewrite, and large values are only touched during dedicated GC passes.

Key design choices:

| Property | Detail |
|---|---|
| Key storage | Single skip-list memtable → sharded L0/L1 SSTables (per-bucket LSM) |
| Value storage | Sharded append-only value log, split into segment files (256 MiB by default) |
| Durability | Write-ahead log (WAL): every write returns only once a WAL fsync covers it; concurrent writes share fsyncs (group commit) |
| Concurrency | Reads run in parallel; value-log writes lock one bucket; every write takes the one WAL lock for its fsync; lock-free reclamation so readers never block a cleanup pass |
| Serialization | Compact binary encoding for typed values, with a checksum on every record |
| TTL | Native per-record expiry tracked in the value log |
| Namespaces | Logical isolation within a single DB; each namespace has its own LSM shards and value-log shards |
| Background workers | LSM compaction, value-log GC, WAL cleanup, TTL eviction — each on its own async task |
| Hashing | Fast, SIMD-accelerated hashing for bucket assignment |
| Prefix scan | SIMD-accelerated prefix scan across all layers — see below |
| Atomic read-modify-write | `merge(key, operand, closure)` — reads a key, runs your closure over `(existing, operand)`, and writes the result back as one indivisible step — see below |

The WAL is written before every mutation. On startup the engine replays any WAL segments that postdate the last LSM flush, ensuring no committed write is lost after a crash.

#### Atomic read-modify-write with `merge`

`put` overwrites blindly, so any value that depends on the value already stored —
a counter, a running total, a set being accumulated — cannot be written safely
with `get` → compute → `put`: two callers read the same value and the second
write erases the first one's update.

`merge` performs that sequence atomically. It takes the same `(key, value)` as
`put`, plus a closure that receives `(existing, operand)` and returns
`Ok(Some(new))` to write, `Ok(None)` to delete, or `Err` to abort without
writing anything.

```rust
// Increment a counter by the operand, creating it at zero. Safe from any
// number of tasks.
let total = db
    .merge(b"visits".to_vec(), 1u64.to_le_bytes().to_vec(), |existing, operand| {
        let current = existing.map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
        let step = u64::from_le_bytes(operand.try_into().unwrap());
        Ok(Some((current + step).to_le_bytes().to_vec()))
    })
    .await?;
```

Atomicity comes from a striped per-key lock that sits above the WAL lock and is
held across the read, the closure, the WAL append and the in-memory apply. Every
write path takes it, so a blind `put` cannot land in the middle of a merge
either. The WAL records only the *result*, as an ordinary upsert or delete — so
crash recovery is completely unchanged, and nothing re-runs your closure at
replay. `merge` and its rkyv twin `merge_typed` are on `AsyncDb` and
`AsyncNamespace`.

The guarantee is **per key** — it is not a transaction, and minnal still has no
multi-key transaction primitive.

#### Prefix scan with SIMD acceleration

`scan_prefix` returns all live key-value pairs whose keys start with a given byte prefix. It merges results across all storage layers — active memtable, read-only memtable, L0 SSTables, and the L1 SSTable — deduplicating by key and honouring tombstones. minnal uses it internally, for results it needs whole (every store's schema at open, say). Applications page through a prefix instead, with the cursor-paginated `scan`: the prefix as the first cursor and `prefix_upper_bound(prefix)` as the end, so each page reads only its own values.

Three layers of acceleration keep prefix scans fast even as data accumulates across layers:

**1 — A stored key prefix for instant comparison**

Every skip-list node and every SSTable record stores the first 8 bytes of its key as a single integer. For prefixes up to 8 bytes, matching reduces to one integer comparison — no byte-by-byte string walk needed. Only prefixes longer than 8 bytes fall back to a direct byte comparison.

**2 — File-level bounds pruning**

Each SSTable file records the smallest and largest key prefix it contains. Before scanning a file, the engine checks whether the search prefix can possibly fall within those bounds. Files whose range excludes the target are skipped entirely, with no I/O.

**3 — SIMD key comparison in skip-list traversal**

When two keys share the same 8-byte prefix, the skip list falls back to a full byte-by-byte comparison to resolve the order — and that comparison itself is SIMD-accelerated, with AVX-512/AVX2 on x86_64 and NEON on Apple Silicon, comparing 16 or more bytes per step instead of one. See [SIMD coverage by architecture](minnal_db/README.md#simd-coverage-by-architecture) for the full breakdown.

The SIMD paths are also used for all ordered key lookups and range scans in the skip list, not just prefix scans, so the benefit extends across all read paths.

### Layer 2 — Field Indexing (RoaringBitmap, part of `kv-store`)

The KV engine can find a document by its primary key, but answering a question like "which documents have `status = active` and `age >= 18`?" needs a secondary index. Field indexing is built into the engine (the `index` module): fast predicate queries over document fields.

Each indexed field maintains a `FieldIndex` — an ordered map from each field value to a `RoaringBitmap` of the row IDs holding it. Being ordered is what lets a range predicate (`age >= 18`) walk just the values in range. The bitmaps live in memory-mapped files, so the OS page cache handles warm and cold access naturally, and the bitwise `AND`/`OR`/`NOT` operations that combine them are SIMD-accelerated on both x86_64 and Apple Silicon. A query string such as `status = "active" AND age >= 18` is turned into an AST by a small lexer and parser, then evaluated against the live indices. Three value types are supported — `str`, `int`, and `bool` — and a field may hold a list of them (`skills CONTAINS "rust"`); see [`List-Fields-Design.md`](minnal_db/src/field_index/docs/List-Fields-Design.md).

Each field index is updated in memory on every write and checkpointed to disk every couple of seconds, recording the WAL position it reflects. After a crash, the index replays the WAL from that position, so it never has to be rebuilt from scratch.

For the full design — how field attributes are created, updated, stored, and recovered after a crash — see [`Field-Index-Architecture.md`](minnal_db/src/field_index/docs/Field-Index-Architecture.md).

### Layer 3 — Semantic Search (Vector Quantisation + ANN, `semantic-search`)

Field indices answer *exact* questions. Semantic search answers *fuzzy* ones — "find the records that mean something similar to this query" — by comparing embedding vectors rather than literal values. It applies to any text-valued store: the indexed embedding fields of a JSON document store, or the string values of a `value_type = str` KV store (both expose a `semantic-search` endpoint).

The `semantic-search` feature implements this as IVF (Inverted File Index) approximate nearest-neighbour search with **RaBitQ** quantisation and a **two-pass** sparse→dense search algorithm. The subsections below build it up step by step: how each store partitions its embeddings, how values are quantised at write time, and how a query is resolved.

#### IVF Partitions

Each store partitions its own embeddings into **postings**: groups of nearby chunk vectors, each with a centre. Nothing is fitted in advance and no centroid file is needed. A store that enables semantic search starts with a single posting, and a background task keeps the partition in shape as documents arrive and leave, following SPFresh's LIRE protocol (see [Acknowledgements](#spfresh); the design, its parameters and trade-offs are in [Semantic-Search-Architecture.md §3](minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#3-dynamic-partitioning-the-ivf-index)):

- **Split.** A posting that grows past twice `target_posting_size` (default 128 chunks) is divided in two by balanced 2-means on its stored codes.
- **Reassign.** After a split, any chunk of the two halves or of the 64 nearest postings that is now closer to another posting's centre moves to its nearest posting.
- **Merge.** A posting that deletes have shrunk to under a tenth of the split size (22 chunks at the default target) is folded into a nearby one.

Every step is journalled, so a crash at any point is finished on restart. `POST /admin/indices/{ns}/vector/rebuild` re-clusters a whole store from its stored codes (k-means, no embedding calls). A partition grown one split at a time can trail a fresh fit when a search reads only a small share of the store; to see whether a rebuild helps, run `GET /admin/indices/{ns}/vector/recall-check` before and after it with the same `seed`.

This partitioning is what makes Pass 1 cheap: every document's sparse chunks are stored keyed by their posting, so a query only has to scan the chunks of the postings nearest it instead of the whole corpus. The postings are chosen by an **exact** nearest-centre scan, and the store's `max_probes` nearest are read (default 256; every posting of a store with fewer). There is deliberately **no precomputed neighbour graph over the postings**: at the counts in use, this exhaustive scan takes microseconds and yields the *exact* nearest postings, whereas an approximate graph traversal would trade away recall for no meaningful speed-up.

#### Dual Quantisation at Index Time

Each document write triggers a **single embedding service call** that embeds one ordered payload list — `[whole_text, chunk₀, chunk₁, …]` — in one round trip (one GPU batch of `N+1`), then splits the order-preserving response by position into two complementary sets of quantised entries:

1. **MultiBit (dense)** — one embedding for the entire document, quantised to 8 bits per dimension. Stored in a `{ns}_dense_vector` companion namespace keyed directly by `doc_id`. At 8 bits, a 768-dimensional embedding compresses from ~3 KB (f32) to ~768 bytes — a 4× reduction with high recall fidelity.

2. **Chunk codes (sparse)** — the document text is split into overlapping chunks using a sliding window (`window_size`, `sliding_size`). Each chunk is independently embedded and quantised to 1 bit per dimension by default. Stored in a `{ns}_sparse_vector` namespace under composite keys `[posting_id (4 bytes) || doc_id]`. At 1 bit, each chunk code is 96 bytes — a 32× reduction, enabling fast posting prefix scans over large corpora. A store can choose 2 or 4 bits instead (`vector_index.quantisation.pass1_bits`, fixed once semantic search is enabled): chunks are placed in the right posting more often and Pass 1 hands a better candidate list to Pass 2, at the cost of storage (1.7× at 2 bits, 3× at 4) and, at 4 bits, slower searches. On SciFact and FiQA the final ranking was the same at every width; see [*Choosing a Pass-1 width*](minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#choosing-a-pass-1-width).

A third namespace, `{ns}_sparse_vector_meta`, records which postings hold each document's sparse chunks, and how many, used for stale-key cleanup on delete and upsert, to count each posting's size, and to find a given document's chunks.

#### Two-Pass Search

**Pass 1 — Sparse (chunk codes):**
1. The query text is embedded **once, whole** (or fetched from the `system_qemb_cache` TTL namespace; TTL configurable via `query_embedding_cache_ttl_secs`, default 1 day). Queries are not chunked — this one vector is used by both passes.
2. The `max_probes` postings nearest the query vector by Euclidean distance are chosen (every posting, when the namespace has fewer). Under the store's default `probe_strategy`, `adaptive`, a search whose nearest postings hold fewer than `first_pass_top_k` documents (or, with a predicate, matching documents) reads the next-nearest in further rounds until it has that many, up to `probe_ceiling` postings (default 4,096).
3. All chunk-code entries for the probed postings are scanned from `{ns}_sparse_vector`.
4. An optional attribute-predicate filter is applied per candidate (only in this pass) — non-matching documents are excluded.
5. Candidates are scored with **ColBERT MaxSim** (see [Acknowledgements](#colbertv2)), which for the single query vector is each document's best-matching chunk: `max_j ⟨q, d_j⟩` across all probed postings.
6. `first_pass_top_k` candidates (a store search setting, default 1,000) are retained: first those found in the `max_probes` nearest postings, then the best of the rest by their Pass 1 score.

**Pass 2 — Dense (MultiBit):**
1. MultiBit entries for all sparse candidates are fetched directly from `{ns}_dense_vector` by `doc_id` in one batch — a direct lookup per candidate, no posting scan.
2. Candidates are scored in parallel. Whole-document codes are encoded against a zero centre, so one estimator serves every candidate.
3. If the store sets a `chunk_weight` (0 to 1, default 0), each score is averaged with the document's best chunk score, which counts for that share. This can rank long documents better when a single passage is what makes them relevant.
4. The top-K results are returned, highest score first.

The attribute-predicate filter is applied **only in Pass 1**. Pass 2 operates on the already-filtered candidate list.

A predicate that matches at most `first_pass_top_k` documents skips the postings altogether: every match's MultiBit entry is fetched by `doc_id` and scored as in Pass 2, so a selective predicate gets its true best matches wherever their chunks are filed. Above that, the store's `filter_strategy` decides. Under the default, `auto`, the search estimates what each way would cost from the number of matches and the size of the index and takes the cheaper. An index search that finds the matches much sparser near the query than estimated stops and scores every match instead.

#### RaBitQ Quantisation

RaBitQ encodes a floating-point vector as a compact bit string plus scalar correction factors (`addition_factor`, `scaling_factor`) and a per-vector `error_bound`. The error bound guarantees that the estimated dot product deviates from the true dot product by at most `error_bound` with high probability.

Accuracy is validated in the test suite: at 8 bits, the relative error against the exact dot product (computed on full-precision f32 vectors with simsimd) is consistently below 0.1%.

#### Embedding Service

The embedding service is an external HTTP endpoint. Chunking/tokenisation happens in minnal (`semantic_search::chunking`); the service receives a batch of pre-prepared payload strings (one per chunk) and returns a parallel array of embeddings — one embedding per payload, in the same order. One service can load several models, so every request names the model in its path; `{model}` is the store's `vector_index.embedding_model` (e.g. `gemma` or `qwen`):

```
POST {base_url}/embedding/{model}/document   {"payloads": [str, ...], "dimensions": N}  →  {"embeddings": [[f32], ...]}
POST {base_url}/embedding/{model}/query      (same request/response shape)
GET  {base_url}/healthcheck                  → {"status": ..., "models": {"<model>": {"status": "ok", ...}, ...}}
```

A model the service was not started with answers 404. At startup the server checks, for each model an existing store uses, that the healthcheck lists it as ready and that a probe embedding through both endpoints has the store's `embedding_dim` dimensions; a failure is logged and semantic search reports the error at request time. The same probe runs when a store enables semantic search, and a model the service does not serve fails that request (422).

#### Using Another Embedding Model

The set of models is **data-driven**: no code change, recompile or centroid file is needed. To use a model:

1. **Serve it from the embedding service.** minnal sends the store's model name (lower-cased) as the `{model}` segment of every request (`/embedding/e5/document` and `/embedding/e5/query` for `e5`), so the service must load a model under that key. The companion service serves `gemma` and `qwen`; another model needs adding to the service first.

2. **Name it in the store's schema** when creating the store or enabling semantic search: `"vector_index": {"embedding_model": "e5", "embedding_dim": 1024}`. The server asks the service to embed a probe with that model and rejects the request (422) if the model is not served or answers at another dimension. The store grows its own partition from its documents.

3. **Optionally restrict the models** a server accepts, in its TOML config:

   ```toml
   [[semantic_search.supported_models]]
   name      = "e5"
   dimension = 1024
   ```

   With entries, a store may use only the listed models at their dimensions; without any, every model the service serves.

A store's model and dimension are fixed once set, because its stored vectors come from that model. To search a corpus with another model, create a new store for it.

For the full end-to-end design — embedding generation, dual quantisation, index structure, two-pass query execution, storage layout, crash recovery, and hybrid search — see [`Semantic-Search-Architecture.md`](minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md).

### Layer 4 — Document Store + KV Store (`doc-store`)

The engine, field indexing, and vector search are independent capabilities — one stores bytes, one indexes fields, one searches vectors. The `doc-store` feature is where they come together: it presents them as a coherent document model, exposing two distinct store types behind a unified `DocStore` handle.

**Document stores (`DocStoreSchema`)**

Each document namespace declares:
- A primary key type (`uuid`, `u64`, `u128`, or `str` of up to 50 bytes)
- Up to 10 field indices (typed: `str`, `int`, or `bool`, each holding one value or a list of them)
- Any number of non-indexed attribute declarations
- Whether semantic search is enabled and which fields to embed

**KV stores (`KvStoreSchema`)**

A simpler, schema-lite alternative backed by the same minnal_db namespace. Each KV namespace declares:
- A key type: `str` (UTF-8 bytes) or `int` (an `i64`, encoded so byte order is numeric order — negatives included — for ordered scans)
- A value type: `int`, `str`, `f32`, or `vec_f32`
- Optionally `semantic_search_enabled = true` when `value_type = str`

KV stores have no field indices; field-index predicate queries belong to document stores only. Both store types support range scans and prefix scans. Both kinds of schema are kept inside the database, in the system namespace `system_schema` (key: the store's name, value: its schema as JSON), and are told apart by a mandatory `store_type` field (`"doc"` vs `"kv"`) that every schema must declare. A schema write goes through the write-ahead log like any other write, so it is durable when the call returns. The server reads schemas from an in-memory copy that every schema change updates, so no request reads them from disk. Store names may not be `system` or start with `system_`; those are reserved for system namespaces.

**Index builds**

Adding an index to a namespace that already has documents triggers a background rebuild. Progress is saved in a record in the `system_namespace_maintenance` namespace, written through the WAL. If the server is stopped mid-build, it finds the unfinished build on the next startup and resumes from the last saved point — no data is lost.

**Semantic search integration — async vector indexing**

When `semantic_search_enabled` is `true` and an embedding field is declared, every `put` (or `kv_put`) call automatically:
1. Extracts the nominated text field from the JSON document.
2. Enqueues a `(namespace, doc_id, text)` entry in a durable system-wide vector-index queue (`system_pending_vec_index` KV namespace), then writes the document, as two separate single-op writes (see *Crash recovery* below).
3. A background `VecIndexWorker` drains the queue: it calls the embedding service, quantises the result, writes the `VectorIndex` to the companion stores, then removes the queue entry. The worker is idempotent, so a crash between those writes simply re-processes the entry.

Document writes return immediately without blocking on the embedding service. Vector index entries may lag slightly behind the most recent writes. If the embedding service is temporarily unavailable, entries are retried with configurable back-off (see `[vector_index]` below).

**Crash recovery.** Because the queue entry and the document are two separate writes, every write queues first. A crash between them leaves a queue entry for a write that never landed, never a changed document with nothing queued. Before acting on an entry, the worker compares it with the document and rewrites it to match what the document holds. So after a crash the worker only drains the queue; nothing scans the documents. Details: [`Semantic-Search-Architecture.md`](minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#crash-recovery-the-queue-comes-first).

### Layer 5 — REST API (`minnal_db_api`)

An [Axum](https://github.com/tokio-rs/axum) HTTP server (the `minnal_db_api` binary crate) that wraps `minnal_db` (with `doc-store` + `semantic-search`) in a full REST interface. At startup it loads every store's schema into memory, so requests can validate and route without touching disk first. It then serves all store, document, index, and semantic-search endpoints, tracking which namespaces have an index build or cleanup in progress so concurrent admin operations on the same namespace are rejected rather than racing each other. The web console is part of the same routes, at `/ui/`, and uses only this API.

---

## Salient Features

The layered architecture above produces a specific set of capabilities. The table below summarises what minnal offers and where each feature comes from in the stack.

| Feature | Detail |
|---|---|
| **WiscKey-style KV engine** | Keys and values stored separately. LSM tree stays small; large values avoid compaction churn. |
| **Multi-namespace isolation** | Each logical store has independent LSM, value-log, and index shards. |
| **Crash-safe WAL** | All mutations go through a WAL before they reach the memtable. Replay on startup. |
| **Background GC** | Value-log GC reclaims space from deleted/overwritten entries. Tunable waste threshold. |
| **SIMD-accelerated prefix scan** | `scan_prefix` merges across all storage layers, using a stored key fingerprint and file-level bounds to skip work before falling back to a SIMD-accelerated byte comparison. See [Prefix scan with SIMD acceleration](#prefix-scan-with-simd-acceleration) above. |
| **RoaringBitmap field indices** | Compressed, SIMD-accelerated bitmap indices for `str`, `int`, and `bool` fields and lists of them. |
| **Restartable index builds** | Checkpoint files track progress; interrupted builds resume automatically on startup. |
| **IVF + RaBitQ two-pass vector search** | Sparse first pass scans compact chunk embeddings (1 bit per dimension by default, 32× compression vs f32; 2 or 4 bits per store) over the nearest IVF postings for fast candidate selection; dense second pass re-ranks using multi-bit whole-doc embeddings (4× compression) for high-precision scoring. |
| **Async vector indexing** | Document writes enqueue a pending embedding job and return immediately. A background worker (round-robin across namespaces, bounded concurrency) drains the queue and retries on failure. Configurable retry budget and concurrency under `[vector_index]`. |
| **Quantisation error bounds** | Per-document `error_bound` field gives a theoretical guarantee on the dot-product estimate. |
| **Filtered semantic search** | Combine ANN scoring with an index predicate in a single request. |
| **Schema amendments** | Non-indexed attributes can be added, updated, or removed at any time without downtime. |
| **Four doc key types** | `uuid`, `u64`, `u128` (stored big-endian so range scans return ascending order), and `str` (up to 50 bytes, stored as-is so byte order is string order). |
| **KV store** | Schema-lite namespaces (`store_type: "kv"`, data under `/stores/{ns}/kv`) for raw key-value data. Key types: `str`, `int`. Value types: `str`, `int`, `f32`, `vec_f32`. Range scan and prefix scan exposed via REST. Same durability guarantees as doc stores; no field indices. |
| **JSONL bulk loader** | `minnal_tools bulk_load` streams arbitrarily large JSONL files into a namespace via the REST API — document stores by default, KV stores with `--kv` — optionally importing the store's schema first (`--schema`). |
| **Self-contained core** | Storage, field indexing, vector quantisation, ANN search, and the server all run in a single Rust process. The **one** external dependency is the embedding service — and only when semantic search is enabled: embedding *generation* is delegated to an HTTP endpoint, while quantisation and search stay in-process. KV and document storage, field indexing, and predicate queries need nothing external. |

---

## Quickstart & Usage

The hands-on walkthrough — building the binaries, running the server, bulk-loading
sample data, and every REST and embedded example — lives in a dedicated guide:

**→ [Quickstart & Usage Guide](QUICKSTART.md)**

It is organised by how you run minnal and which store type you use:

- **[Getting Started](QUICKSTART.md#getting-started-bulk-load-a-store-and-query-it)** — the fastest end-to-end path: stage the release, start the server, bulk-load a bundled sample dataset, and query it.
- **[Using minnal as a Service (REST)](QUICKSTART.md#using-minnal-as-a-service-rest)** — start the server, then work with [document and KV stores](QUICKSTART.md#document-and-kv-stores-rest-api) (CRUD, predicate queries, semantic search — full endpoint reference in [`minnal_db_api`](minnal_db_api/README.md)), plus [bulk loading](QUICKSTART.md#bulk-loading), [configuration](QUICKSTART.md#configuration), [admin/monitoring](QUICKSTART.md#admin-and-monitoring), [logging](QUICKSTART.md#logging), and [durability & recovery](QUICKSTART.md#write-durability-and-recovery).
- **[Embedded Quickstart](minnal_db/QUICKSTART.md)** — add `minnal_db` to a Rust process for in-process storage; feature selection (`kv-store`/`doc-store`/`semantic-search`) and code examples.
- **[Scripts & Config](QUICKSTART.md#scripts-and-config)** — the `release.sh`/`start.sh`/`run_tool.sh` helpers, the bundled `curl` example scripts, vector index partitions, and the annotated sample config.

---

## Repository Structure

The workspace is a **single publishable library crate** (`minnal_db`, with the
field index, semantic search and document store as feature-gated modules) plus
two binary crates.

```
minnal/
├── minnal_db/              ← the library crate (all layers, feature-gated)
│   ├── QUICKSTART.md       ← embedded quickstart + feature selection
│   ├── README.md           ← detailed KV engine documentation
│   └── src/
│       ├── storage/        ← LSM tree and value log
│       ├── kv_store/       ← one namespace's storage and live field indexes
│       ├── namespace/      ← the saved list of namespaces and their schemas
│       ├── field_index/    ← RoaringBitmap field indexing (part of kv-store)
│       ├── db/             ← the engine: AsyncDb, the coordinator, both WALs, workers
│       ├── vector_index/   ← each store's vector-index settings (doc-store)
│       ├── semantic_search/← IVF clustering, RaBitQ quantisation, vector↔KV bridge (semantic-search)
│       └── doc_store/      ← JSON document and typed KV stores (doc-store)
├── minnal_db_api/          ← Axum REST API server (binary, and its routes as a library)
│   ├── README.md           ← full REST API reference with curl examples
│   └── ui/                 ← the web console, compiled into the server
├── minnal_tools/            ← minnal_tools binary (bulk_load and future tools)
├── service/
│   ├── scripts/            ← release.sh / build_docker.sh / curl examples
│   └── docker/Dockerfile
├── config/sample.toml      ← annotated reference configuration
└── work/bin/               ← generated by release.sh (not committed):
                               minnal_db_api, minnal.toml, start.sh, run_tool.sh
```

Feature selection (`kv-store` default, `doc-store`, `semantic-search`) and the
embedded API are covered in [`minnal_db/QUICKSTART.md`](minnal_db/QUICKSTART.md);
the detailed engine internals in [`minnal_db/README.md`](minnal_db/README.md).
For the full REST API reference — endpoints, error codes, predicate syntax, and
on-disk layout — see [`minnal_db_api/README.md`](minnal_db_api/README.md).

---

## Acknowledgements

### WiscKey

The storage engine at the core of minnal is directly inspired by the WiscKey paper. The key insight — storing only keys in the LSM tree and large values in a separate append-only log — is the foundational design decision of `minnal_db`.

> **WiscKey: Separating Keys from Values in SSD-Conscious Storage**
> Lanyue Lu, Thanumalayan Sankaranarayana Pillai, Andrea C. Arpaci-Dusseau, Remzi H. Arpaci-Dusseau
> *USENIX FAST '16*
> https://www.usenix.org/conference/fast16/technical-sessions/presentation/lu

### RaBitQ

The quantisation scheme used in the `semantic-search` layer is RaBitQ, which provides a tight theoretical error bound on the estimated inner product between a quantised document vector and a full-precision query vector. This bound is what populates the `error_bound` field in semantic search responses.

> **RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search**
> Jianyang Gao, Cheng Long
> *ACM SIGMOD '24*
> https://dl.acm.org/doi/10.1145/3654970

The reference C++ implementation of RaBitQ, which informed the multi-bit quantisation and distance estimation code in this project, is available at:

> https://github.com/gaoj0017/RaBitQ

### ColBERTv2

Pass 1 scores a document by ColBERT's late-interaction MaxSim: each query vector is matched against every one of the document's vectors, and the best match counts. ColBERTv2 also showed that a multi-vector index stays small when each vector is stored as its nearest centroid plus a low-bit residual; minnal's chunk codes (1 bit per dimension by default) are likewise encoded relative to their posting's centre. minnal applies both ideas to sentence-window chunk embeddings rather than to per-token embeddings, and embeds the query as a single vector, so MaxSim picks each document's best-matching chunk.

> **ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction**
> Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts, Matei Zaharia
> *NAACL '22*
> https://arxiv.org/abs/2112.01488

### PLAID

PLAID is the retrieval engine for ColBERTv2 indexes. It finds candidates through the centroids nearest the query and scores them cheaply from compressed data, so that only a short list gets the full, more expensive score. minnal's two-pass search has the same shape: Pass 1 scores the chunk codes in the probed postings to choose candidates, and Pass 2 rescores only those. Unlike PLAID, Pass 2 rescores a separate 8-bit whole-document vector rather than decompressing the first pass's vectors.

> **PLAID: An Efficient Engine for Late Interaction Retrieval**
> Keshav Santhanam, Omar Khattab, Christopher Potts, Matei Zaharia
> *ACM CIKM '22*
> https://arxiv.org/abs/2205.09707

The reference implementation of ColBERTv2 and PLAID is available at:

> https://github.com/stanford-futuredata/ColBERT

### SPFresh

The way each store grows and maintains its own IVF partition is SPFresh's LIRE (Lightweight Incremental REbalancing) protocol: a posting that grows too large is split, the nearby vectors the split leaves misplaced are reassigned, and postings that shrink too small are merged, all in place while the index keeps serving reads and writes. minnal follows LIRE's split, reassignment and merge rules and uses the parameters of its reference implementation, SPTAG. It works on the chunk codes (1 bit per dimension by default) instead of full vectors, uses mean centres instead of medoids, and keeps no replicas; the full list of differences, and why, is in [Semantic-Search-Architecture.md §3.8](minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#38-where-minnal-differs-from-spfresh).

> **SPFresh: Incremental In-Place Update for Billion-Scale Vector Search**
> Yuming Xu, Hengyu Liang, Jin Li, Shuotao Xu, Qi Chen, Qianxi Zhang, Cheng Li, Ziyue Yang, Fan Yang, Yuqing Yang, Peng Cheng, Mao Yang
> *ACM SOSP '23*
> https://arxiv.org/pdf/2410.14452 (the protocol is §3, *LIRE Protocol Design*)

The reference implementation of the update protocol is part of Microsoft's SPTAG library:

> https://github.com/microsoft/SPTAG

### RoaringBitmap

The field indexing layer (the `index` module) uses Roaring Bitmaps as its compressed bitmap representation. Roaring Bitmaps partition a 32-bit integer space into 65 536 chunks and choose the most space-efficient container type (array, bitset, or run-length encoded) per chunk, giving excellent compression on both sparse and dense sets while keeping set operations fast.

> **Roaring Bitmaps: Implementation of an Optimized Software Library**
> Daniel Lemire, Owen Kaser, Nathan Kurz, Luca Deri, Chris O'Hern, François Saint-Jacques, Gregory Ssi-Yan-Kai
> *Software: Practice and Experience, 2018*
> https://arxiv.org/abs/1709.07821

The canonical Java reference implementation, which established the on-disk format and container selection heuristics, is available at:

> https://github.com/RoaringBitmap/RoaringBitmap

---

## License

Licensed under the [Apache License, Version 2.0](http://www.apache.org/licenses/LICENSE-2.0). Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See [LICENSE](LICENSE) for the terms.
