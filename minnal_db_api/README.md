# minnal_db_api — REST Service

The `minnal_db_api` binary exposes minnal's document and key-value stores over an HTTP REST API. It is a thin Axum server built on the [`minnal_db`](../minnal_db) crate (with the `doc-store` and `semantic-search` features enabled). For **embedded** in-process use instead, see [`minnal_db/QUICKSTART.md`](../minnal_db/QUICKSTART.md).

The crate is also a library, for a program that embeds `minnal_db` and wants to serve this API itself. Only one program at a time can open a database, so without this, tools that use the REST API cannot reach a database that another program has open. `minnal_db_api::router(AppState::new(store, embedding_service))` returns the routes as an axum `Router`, which can be served under a path of its own with `nest`. The web console is among those routes: an API served under `/engine` has its console at `/engine/ui/`. The crate's documentation (`minnal_db_api/src/lib.rs`) has an example. The API has no authentication, so the program that serves it has to control who can reach it.

Both store kinds live under a single `/stores` path; the kind is set by a mandatory `store_type` field at creation and resolved from the schema thereafter.

**Document stores** (`store_type: "doc"`) — JSON objects stored by a typed primary key, with optional field-level indices and semantic search; data under `/stores/{ns}/docs`.

**KV stores** (`store_type: "kv"`) — schema-lite namespaces for raw typed key-value data, with optional semantic search on string values; data under `/stores/{ns}/kv`.

---

## Table of contents

- [Quick start](#quick-start)
- [Quick reference](#quick-reference)
- [Configuration](#configuration)
- [Concepts](#concepts)
  - [Namespace](#namespace)
  - [Key types](#key-types)
  - [Indices](#indices)
  - [Attributes](#attributes)
  - [Semantic search (async vector indexing)](#semantic-search-async-vector-indexing)
  - [KV store](#kv-store-concept)
  - [Store states and index jobs](#store-states-and-index-jobs)
- [REST API reference](#rest-api-reference)
  - [Store lifecycle](#store-lifecycle)
  - [Index management](#index-management)
  - [Document CRUD](#document-crud)
  - [Queries](#queries)
  - [Semantic search (document stores)](#semantic-search-document-stores)
  - [KV store creation](#kv-store-creation)
  - [KV CRUD](#kv-crud)
  - [KV range scan](#kv-range-scan)
  - [KV prefix scan](#kv-prefix-scan)
  - [KV semantic search](#kv-semantic-search)
  - [Admin Stores API](#admin-stores-api)
  - [Index jobs and the lifecycle audit log](#index-jobs-and-the-lifecycle-audit-log)
  - [Operational & Storage Metrics](#operational--storage-metrics)
  - [Admin Storage API](#admin-storage-api)
  - [Admin Indices API](#admin-indices-api)
- [Predicate syntax](#predicate-syntax)
- [Error responses](#error-responses)
- [Bulk loading data](#bulk-loading-data)
- [On-disk layout](#on-disk-layout)

---

## Quick start

### 1 — Build

```bash
cargo build --release -p minnal_db_api
```

The binary is at `target/release/minnal_db_api`.
It uses jemalloc as its memory allocator, which the first build compiles
from source (it needs a C compiler and `make`). Under concurrent load jemalloc is
faster than the system allocator and holds far less memory.

### 2 — Start the server

Run with built-in defaults (data stored under `./data/`):

```bash
./target/release/minnal_db_api
```

Or point it at a config file:

```bash
./target/release/minnal_db_api /path/to/config.toml
```

The server listens on `0.0.0.0:8080` by default. Its web console is at
<http://localhost:8080/ui/>; [`ui/README.md`](ui/README.md) is its guide.

**Neither the API nor the console has a login.** Whoever can reach the address can
read, change and delete everything. Set `[api] listen_addr = "127.0.0.1:8080"` to
allow only programs on the same machine.

### 3 — Create a store

```bash
curl -s -X POST http://localhost:8080/stores \
  -H 'Content-Type: application/json' \
  -d '{
    "namespace": "users",
    "store_type": "doc",
    "key_type": "uuid",
    "attributes": [],
    "indices": [
      {"field": "status", "index_type": "str"},
      {"field": "age",    "index_type": "int"}
    ]
  }'
# → 202 Accepted  {"namespace":"users","state":"creating"}
```

The store is set up in the background and takes requests once `GET /stores`
lists it as `"created"`, a moment later (see [Store states and index
jobs](#store-states-and-index-jobs)).

### 4 — Write a document

```bash
curl -s -X PUT \
  "http://localhost:8080/stores/users/docs/550e8400-e29b-41d4-a716-446655440000" \
  -H 'Content-Type: application/json' \
  -d '{"name": "Alice", "status": "active", "age": 30}'
# → 204 No Content
```

### 5 — Read it back

```bash
curl -s \
  "http://localhost:8080/stores/users/docs/550e8400-e29b-41d4-a716-446655440000"
# → {"name":"Alice","status":"active","age":30}
```

### 6 — Query by index

```bash
curl -s -X POST http://localhost:8080/stores/users/query \
  -H 'Content-Type: application/json' \
  -d '{"predicate": "status = \"active\" AND age >= 18"}'
# → {"results":[{"id":"550e8400-e29b-41d4-a716-446655440000","doc":{"age":30,"name":"Alice","status":"active"}}],
#    "page_no":1,"page_size":20,"total":1,"degraded_fields":[]}
```

---

## Quick reference

Every endpoint at a glance, grouped by task. The [REST API reference](#rest-api-reference) below documents each one in detail, including request/response bodies and error cases.

**Store lifecycle (both kinds):**

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `POST` | `/stores` | `202` | Create a store (`store_type` in body selects doc vs KV); set up in the background |
| `GET` | `/stores` | `200` | List all stores (doc and KV; each carries its `store_type` and `state`) |
| `DELETE` | `/stores/{ns}` | `202` | Drop a store and all its data, in the background (kind resolved from its schema) |
| `GET` | `/stores/{ns}/schema` | `200` | Fetch a store's current schema |
| `PATCH` | `/stores/{ns}/schema` | `204` | Add / update / remove a non-indexed attribute (doc stores only); `202` when it removes the last embedding field |

**Document store data:**

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `GET` | `/stores/{ns}/indices` | `200` | The store's field-index builds and vector reindex, with progress |
| `POST` | `/stores/{ns}/indices` | `202` | Add an index (a `field_build` job) |
| `DELETE` | `/stores/{ns}/indices/vector` | `202` | Drop the vector index (a `vector_cleanup` job) |
| `DELETE` | `/stores/{ns}/indices/{field}` | `202` | Drop a field index (a `field_drop` job) |
| `PUT` | `/stores/{ns}/docs/{id}` | `204` | Upsert a document |
| `GET` | `/stores/{ns}/docs/{id}` | `200` | Retrieve a document by primary key |
| `DELETE` | `/stores/{ns}/docs/{id}` | `204` | Delete a document |
| `GET` | `/stores/{ns}/docs?start=&end=` | `200` | Range scan in primary-key order |
| `GET` | `/stores/{ns}/docs/prefix?prefix=` | `200` | Prefix scan over document keys |
| `POST` | `/stores/{ns}/query` | `200` | Index predicate query |
| `POST` | `/stores/{ns}/semantic-search` | `200` | ANN similarity search (`semantic_search_enabled` only) |
| `POST` | `/stores/{ns}/semantic-search/filtered` | `200` | ANN search restricted by an index predicate |

**KV store data:**

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `PUT` | `/stores/{ns}/kv/{key}` | `204` | Set a value |
| `GET` | `/stores/{ns}/kv/{key}` | `200` | Get a value by key |
| `DELETE` | `/stores/{ns}/kv/{key}` | `204` | Delete a key |
| `GET` | `/stores/{ns}/kv?start=&end=` | `200` | Range scan in key order |
| `GET` | `/stores/{ns}/kv/prefix?prefix=` | `200` | Prefix scan (`key_type = str` most useful) |
| `POST` | `/stores/{ns}/kv/semantic-search` | `200` | ANN search (`value_type = str` only) |

**Schema export / import (admin):**

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `GET` | `/admin/stores/{ns}/schema/export` | `200` | Download a store's schema as a JSON attachment (doc or KV) |
| `POST` | `/admin/stores/import` | `202` | Create a store from an exported schema (`store_type` selects the kind) |
| `GET` | `/admin/stores/{ns}/row-count` | `200` | Number of documents in a doc-store namespace |

**Index jobs and the lifecycle audit log (admin):**

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `GET` | `/admin/jobs` | `200` | Every store's running index jobs |
| `GET` | `/admin/stores/{ns}/jobs` | `200` | One store's index jobs, running and ended, with progress |
| `DELETE` | `/admin/stores/{ns}/jobs/{job}` | `202` | Cancel a running job |
| `GET` | `/admin/lifecycle/audit` | `200` | Every store create, drop and index-job event, newest first |

---

## Configuration

All settings have built-in defaults so no config file is required to get started.
[`config/sample.toml`](../config/sample.toml) lists every key with its default and
what it does. A key or table the server does not know stops it at startup, so a
misspelt key cannot silently fall back to its default. The same file opens an
embedded database (`minnal_db::ConfigFile`, or `AsyncDb::open_with_config_file`),
which reads every table but `[api]` and `[logging]`.

```toml
# minnal_db_api.toml

[storage]
db_path    = "./data/db"       # where minnal_db stores its files (store schemas included)

[api]
listen_addr = "0.0.0.0:8080"

# ── tuning (optional) ──────────────────────────────────────────────────────

[sync]
records_per_sync = 1000        # fsync the value log every N writes (every write still returns only once a WAL fsync covers it)
commit_delay_us = 0            # main-WAL commit delay; 0 = none (see config/sample.toml)

[scheduled_tasks]
value_log_gc_interval_secs   = 60
wal_gc_interval_secs         = 60
lsm_compaction_interval_secs = 60
ttl_cleanup_interval_secs    = 3600

[thresholds]
value_log_waste_threshold = 30.0   # GC when >30 % of value-log is stale
index_overlay_soft_bytes  = 33554432  # field-index write buffers, all fields together: checkpoint early past 32 MiB
index_overlay_hard_bytes  = 67108864  # … and the writer writes its field's buffer out past 64 MiB

[memtable]
max_capacity = 100000          # skip-list capacity (entries)

[sharding]
num_buckets = 8                # value-log shards

[wal]
segment_size_bytes = 67108864  # 64 MiB per WAL segment

[value_log]
segment_size_bytes = 268435456 # 256 MiB per value-log segment file

[lifecycle]
max_restarts = 3               # runs again of a failed create, drop or index job
restart_backoff_ms = 1000      # wait before each run again
audit_retention_days = 30      # how long GET /admin/lifecycle/audit keeps a record

[vector_index]
retry_wait_secs = 2            # seconds to wait before retrying after an embedding failure
max_retries     = 5            # max attempts per queue entry before it needs manual removal
concurrency     = 6            # max concurrent embedding calls in flight
```

The config file path is resolved in this order:
1. First CLI argument: `minnal_db_api /path/to/config.toml`
2. `MINNAL_CONFIG_FILE` environment variable
3. Built-in defaults (no file needed)

---

## Concepts

A handful of terms recur throughout the API. This section defines them once — namespaces, key types, indices, attributes, and the schema-lite KV store — so the endpoint reference that follows can stay terse.

### Namespace

Each logical document store is called a **namespace**. A namespace:

- Has a unique name made up of ASCII letters, digits, `_`, or `-`
- Stores any number of JSON documents, each identified by a typed primary key
- Has its own schema, indices, and on-disk storage

Multiple namespaces can coexist in the same server instance.

### Key types

The primary key type is chosen at store creation and cannot be changed.

| `key_type` | Description | URL format |
|-----------|-------------|------------|
| `uuid`    | 128-bit UUID | `550e8400-e29b-41d4-a716-446655440000` |
| `u64`     | Unsigned 64-bit integer | `42` |
| `u128`    | Unsigned 128-bit integer | `340282366920938463463374607431768211455` |
| `str`     | UTF-8 string, 1–50 bytes | `acme-corp-2026` (percent-encode reserved characters) |

Integer keys are stored in big-endian byte order and string keys verbatim, so in both cases range and prefix scans return results in ascending key order.

**String keys** are capped at **50 UTF-8 bytes** and may not be empty; violations return `400`. The cap counts bytes, not characters, so a 20-character key of 3-byte code points (60 bytes) is rejected. Keys are ordinary URL path segments, so percent-encode anything reserved (`acme%20corp` for `acme corp`).

A small set of keys is **reserved**, because a static route already claims that path segment and a record stored under it could never be read back. Writing or deleting one returns `400` with an explanatory message:

| Store kind | Reserved keys | Claimed by |
|---|---|---|
| document | `prefix` | `GET /stores/{ns}/docs/prefix` |
| KV | `prefix`, `semantic-search` | `GET /stores/{ns}/kv/prefix`, `POST /stores/{ns}/kv/semantic-search` |

> **Key design:** the storage bucket is selected by hashing only the **first 8 bytes** of the key. String keys sharing a constant leading prefix (`user:profile:…`) all land in one bucket — a hot shard with unbalanced compaction. Put the varying part of the key first (`a3f9-user-profile`), or keep the constant prefix under 8 bytes.

### Indices

Indices enable fast predicate queries (no full collection scan). Each index:

- Covers a single top-level JSON field
- Has a value type: `str`, `int`, or `bool`
- Holds one value of that type, or with `"list": true` an array of them (a *list field*)
- Is built as a [RoaringBitmap](https://roaringbitmap.org/) field index under the hood

**Limits:** up to **10 indices** per namespace, and up to **64 values** in a document's array for an indexed list field.

Adding an index to a store that already has documents triggers a **background rebuild**. The API returns `202 Accepted` immediately; the job activates the index moments later, after which new writes are indexed as they happen, and it back-fills the documents already stored. Use the [progress endpoint](#get-adminindicesprogress) to monitor the rebuild.

Rebuilds are **restartable** — if the server shuts down mid-rebuild, it automatically resumes from the last checkpoint on the next startup.

### Attributes

Non-indexed fields can be declared as **attributes** in the schema. Attributes:

- Are not indexed and do not support predicate queries
- Can be added, removed, or type-updated at any time via `PATCH /stores/{ns}/schema`
- Serve as schema documentation and allow future type-checking

You cannot amend an indexed field's declaration directly — drop the index first, amend, then re-add if needed.

### Semantic search (async vector indexing)

When a store has `semantic_search_enabled = true`, embedding happens **asynchronously** and never blocks a write:

1. A `PUT`/upsert enqueues a pending-embed marker in a durable system queue first, then writes the document (or KV value) as a separate write. The request returns immediately — it does not contact the embedding service.
2. A background worker drains the queue: it calls the embedding service, writes the quantised `VectorIndex` to the companion namespaces (`{ns}_sparse_vector`, `{ns}_dense_vector`, `{ns}_sparse_vector_meta`), then removes the queue entry. The worker is idempotent and retries failures with back-off (`[vector_index]` config); the vector index is **eventually consistent** with the store.

**Robust search results.** The document and its vector index are separate writes that can drift — a crash window on write, or a delete racing the async indexer can leave an index entry whose document is gone. To keep results trustworthy, semantic search **fetches each candidate's document and drops any that no longer exist**, so a search hit always resolves to a live document; orphaned index entries never surface as dangling results.

**Crash recovery.** Writing the document and queuing its embed job are two separate steps, so the queue entry always comes first. A crash between them leaves a queue entry for a write that never landed, never a changed document with nothing queued. Before acting on an entry, the worker compares it with the stored document and rewrites it to match. Deletes follow the same rule: the vectors go first, the document last. After a restart the worker just drains the queue; nothing scans the documents, so no manual step is needed. Details: [`Semantic-Search-Architecture.md`](../minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#crash-recovery-the-queue-comes-first).

To re-embed every document of one namespace (for example after corruption), use [`POST /admin/indices/{ns}/vector/reindex-all`](#post-adminindicesnsvectorreindex-all).

Requires the external embedding service. Each store names its model in its schema (`vector_index.embedding_model`, default `gemma`), and the server asks the service for that model on every embedding request. Enabling semantic search probes the service and fails with `422` if it does not serve the model at the store's dimension; at startup the same probe only logs an error. No centroid file is needed: each store grows its own IVF partition from its documents (see [`GET /admin/indices/{ns}/vector/partition`](#get-adminindicesnsvectorpartition)).

### KV store concept

A **KV store** is a schema-lite namespace managed under `/stores`. Unlike a document store it has:

- No field indices and no predicate queries
- Typed keys (`str` or `int`) and typed values (`str`, `int`, `f32`, `vec_f32`)
- Optional semantic search when `value_type = str`

KV stores share the same underlying minnal_db system catalog, WAL, LSM compaction, and value-log GC as document stores. Its schema is kept with the doc-store schemas in the `system_schema` namespace and distinguished by a mandatory `store_type` field (`"doc"` vs `"kv"`) that every schema must declare.

**Key types:**

| `key_type` | URL path segment | Storage |
|-----------|-----------------|---------|
| `str` | UTF-8 string, 1–50 bytes | raw UTF-8 bytes |
| `int` | decimal integer | `i64`, big-endian with the sign bit flipped, so byte order is numeric order including negatives (ordered scans work correctly) |

`str` keys are subject to the same rules as string document keys: at most 50 UTF-8 bytes, non-empty, and not equal to a reserved route segment (`prefix`, `semantic-search`). See [Key types](#key-types).

**Value types:**

| `value_type` | JSON body | Bytes |
|-------------|-----------|-------|
| `str` | JSON string | UTF-8 |
| `int` | JSON integer | little-endian `i64` |
| `f32` | JSON number | little-endian `f32` |
| `vec_f32` | JSON array of numbers | packed little-endian `f32` array |

---

### Store states and index jobs

Every store is in one of four states, shown as `state` in `GET /stores`:

| State | Data requests | Can be dropped | How it gets there |
|---|---|---|---|
| `creating` | refused (`409`) | no, unless its setup was given up on (`parked`) | `POST /stores` accepted; the store is being set up |
| `created` | yes | yes | set up, and no index job is running |
| `index_maintenance` | yes | no (`409`): wait for its jobs, or cancel them | an index job is running |
| `deleting` | refused (`409`) | already being dropped | `DELETE /stores/{ns}` accepted; its data is being removed |

A store whose create or drop failed every retry the server allows is
*parked*: it stays in its state until the server restarts, and `GET /stores`
shows the last error under `parked`. A store parked while `creating` can be
dropped, which removes what its setup made and frees the name.

Creating and dropping a store, and every operation that builds or removes an
index, run in the background and answer `202 Accepted` at once. The index
operations are **index jobs**:

| Job | Started by | Can be cancelled |
|---|---|---|
| `field_build:{field}` | `POST /stores/{ns}/indices` | yes: the half-built index is dropped |
| `field_drop:{field}` | `DELETE /stores/{ns}/indices/{field}` | no (it is short) |
| `reindex_all` | `POST /admin/indices/{ns}/attribute/reindex-all`, `DELETE /admin/indices/{ns}/attribute/drop-all` | no: its first step drops the old indexes |
| `vector_enable` | `PATCH /stores/{ns}/schema` with `add_embedding_attribute` or `enable_vector_index` | yes |
| `vector_cleanup` | `DELETE /stores/{ns}/indices/vector`, removing the last embedding field | no: a half-removed vector index is no use |
| `vector_reindex` | `POST /admin/indices/{ns}/vector/reindex-all` | yes: it stops enqueueing; what it queued is embedded |
| `partition_rebuild` | `POST /admin/indices/{ns}/vector/rebuild` | until its plan is recorded (after k-means) |

Several jobs of one store may run together, except those that touch the same
index: two jobs on one field, a `reindex_all` and any field job, and any two
vector jobs. A job that would conflict is refused with `409`, naming the job it
waits for. A job's progress is saved as it goes, so a job cut short by a crash
or a restart is picked up where it stopped when the server starts again; a job
that fails is run again a few times (`[lifecycle] max_restarts`), then recorded
as failed. `GET /admin/stores/{ns}/jobs` shows each job's status and progress,
and every create, drop and job event is kept in the [lifecycle audit
log](#get-adminlifecycleaudit). How this is built, and what keeps it safe across crashes and
failures: [Namespace-Lifecycle.md](../minnal_db/docs/Namespace-Lifecycle.md).

---

## REST API reference

All request and response bodies are JSON, and errors are returned as `{"error": "<message>"}`.

Every store — document or KV — lives under a single `/stores` path. The store kind is chosen by the mandatory `store_type` (`"doc"` or `"kv"`) in the create/import payload and resolved from the stored schema thereafter; document stores additionally expose `/docs`, indices, and predicate queries, while KV stores expose `/kv`. A data operation on the wrong kind (e.g. a `/docs` call on a KV namespace) returns `409 Conflict`.

On top of that there's a set of `/admin/*` routes for backup, diagnostics, and bulk index operations. See the [Quick reference](#quick-reference) near the top of this document for every endpoint at a glance; the sections below document each one in detail, grouped by task.

### Store lifecycle

These endpoints create, list, inspect, and drop stores of **either** kind — document or KV — under the single `/stores` path. `POST`/import select the kind via the payload's `store_type`; the other operations resolve it from the stored schema. A store must exist before any data can be written to it. (Attribute amendments via `PATCH` apply to document stores only; `update_vector_search` applies to both kinds.)

#### `GET /stores`

List all stores, document and KV. Each entry carries its `store_type` so callers can tell them apart.

```bash
curl http://localhost:8080/stores
```

```json
[
  {
    "namespace": "users",
    "ns_id": 1024,
    "store_type": "doc",
    "key_type": "uuid",
    "attributes": [],
    "indices": [
      {"field": "status", "index_type": "str"},
      {"field": "age",    "index_type": "int"}
    ],
    "semantic_search_enabled": false,
    "state": "created"
  },
  {
    "namespace": "session-cache",
    "ns_id": 1031,
    "store_type": "kv",
    "key_type": "str",
    "value_type": "str",
    "semantic_search_enabled": false,
    "state": "index_maintenance"
  }
]
```

`state` is the store's [state](#store-states-and-index-jobs): `creating`,
`created`, `index_maintenance` or `deleting`.

---

#### `POST /stores`

Create a new store. The mandatory `store_type` field selects the kind: `"doc"`
for a document store (body fields below) or `"kv"` for a KV store (see
[`KV store concept`](#kv-store-concept) for its `key_type`/`value_type` body).

**Request body (document store, `store_type: "doc"`):**

| Field        | Type             | Required | Description                          |
|-------------|-----------------|----------|--------------------------------------|
| `store_type` | `"doc"`          | yes      | Selects a document store             |
| `namespace`  | string           | yes      | Unique name (`[a-zA-Z0-9_-]+`, at most 128 bytes) |
| `key_type`   | `uuid`/`u64`/`u128`/`str` | yes | Primary key type                |
| `indices`    | array            | yes      | Zero to 10 index specs (may be empty) |
| `attributes` | array            | no       | Non-indexed field declarations       |
| `semantic_search_enabled` | bool | no      | Embed documents for semantic search (default `false`) |
| `embedding_fields` | array of strings | with semantic search | The `str` fields whose text is embedded |
| `vector_index` | object | no | Vector-index settings; any omitted field takes its default (below) |

**Index spec:**

```json
{"field": "status", "index_type": "str"}
```

`index_type` must be `str`, `int`, or `bool`. Two more keys are optional:

- `"list": true` makes it a list field: a document's value must be an array of
  `index_type` values, at most 64 of them. Query it with
  [`CONTAINS`](#predicate-syntax). An array with a value of another type, or too
  many values, is rejected with `400`.
- `"description"` says what the field means. It is stored and returned with the
  schema.

```json
{"field": "skills", "index_type": "str", "list": true, "description": "Skills the person has"}
```

**Attribute definition:**

```json
{"name": "email", "attr_type": "str", "description": "user email address"}
```

An attribute takes `"list": true` as well, for a field that holds an array of
`attr_type` values.

**Example:**

```bash
curl -X POST http://localhost:8080/stores \
  -H 'Content-Type: application/json' \
  -d '{
    "namespace": "orders",
    "store_type": "doc",
    "key_type": "u64",
    "indices": [
      {"field": "state",      "index_type": "str"},
      {"field": "amount_usd", "index_type": "int"},
      {"field": "paid",       "index_type": "bool"}
    ],
    "attributes": [
      {"name": "customer_id", "attr_type": "str"}
    ]
  }'
# → 202 Accepted  {"namespace":"orders","state":"creating"}
```

The store is set up in the background; poll `GET /stores` until its `state` is
`created`. Returns `409` if a store of that name exists, or is still being
dropped, and `503` if the lifecycle governor has stopped (restart the server).

**Example with semantic search.** `vector_index` is optional; whatever it leaves
out takes its default, and the filled-in object is saved in the schema
(`GET /stores/{ns}/schema` shows it). This store chooses 2-bit chunk codes and
fewer probes:

```bash
curl -X POST http://localhost:8080/stores \
  -H 'Content-Type: application/json' \
  -d '{
    "namespace": "articles",
    "store_type": "doc",
    "key_type": "u64",
    "indices": [],
    "attributes": [
      {"name": "title", "attr_type": "str"},
      {"name": "body",  "attr_type": "str"}
    ],
    "semantic_search_enabled": true,
    "embedding_fields": ["title", "body"],
    "vector_index": {
      "embedding_model": "gemma",
      "quantisation": {"pass1_bits": 2},
      "search": {"max_probes": 128}
    }
  }'
# → 202 Accepted  {"namespace":"articles","state":"creating"}
```

| `vector_index` field | Default | Can change later? |
|---|---|---|
| `embedding_model`, `embedding_dim` | `gemma`, 768 | no |
| `chunking.window_size`, `chunking.sliding_size` | 4, 2 (sentences per chunk, sentences between chunk starts) | no |
| `quantisation.pass1_bits` | 1 (allowed: 1, 2, 4 bits per dimension of the chunk codes) | no |
| `search.max_probes`, `min_probes`, `first_pass_top_k`, `top_k` | 256, 1, 1000, 100 | yes, with `update_vector_search` |
| `search.probe_strategy`, `probe_ceiling` | `adaptive`, 4096 | yes, with `update_vector_search` |
| `search.filter_strategy` | `auto` | yes, with `update_vector_search` |
| `search.chunk_weight` | 0 | yes, with `update_vector_search` |
| `maintenance.*` | see the architecture doc | yes, with `update_vector_search` |

Wider chunk codes make the first search pass rank its candidates better and
keep chunks in their nearest partition, at the cost of more storage (1.7× at
2 bits, 3× at 4) and, at 4 bits, slower searches; how to choose is in
[Semantic-Search-Architecture.md, *Choosing a Pass-1 width*](../minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#choosing-a-pass-1-width).
The fixed settings are kept if the vector index is dropped, and re-enabling it
(`enable_vector_index`) with a different value for one of them returns `409`.

---

#### `DELETE /stores/{ns}`

Permanently delete a store and all its documents, indices, and schema. The
store refuses every request at once, and its data is removed in the
background; it disappears from `GET /stores` when it is gone. A drop of a store
already being dropped answers the same.

```bash
curl -X DELETE http://localhost:8080/stores/orders
# → 202 Accepted  {"namespace":"orders","state":"deleting"}
```

Returns `409` while the store is being created (unless its setup was given
up on: see *parked* above), or while an index job of it runs (wait for it, or [cancel it](#delete-adminstoresnsjobsjob)), and `404` for
no store.

---

#### `GET /stores/{ns}/schema`

Fetch the current schema for a namespace.

```bash
curl http://localhost:8080/stores/users/schema
```

```json
{
  "namespace": "users",
  "ns_id": 1024,
  "store_type": "doc",
  "key_type": "uuid",
  "indices": [
    {"field": "status", "index_type": "str"},
    {"field": "age",    "index_type": "int"}
  ],
  "attributes": [
    {"name": "email", "attr_type": "str", "description": "contact email"}
  ],
  "semantic_search_enabled": false
}
```

`ns_id` is the engine's internal id for the namespace, a number. `embedding_fields` appears
when semantic search is enabled.

Returns `404 Not Found` if the namespace does not exist.

---

#### `PATCH /stores/{ns}/schema`

Amend the schema. Cannot be used to change indexed fields — drop the index first.

**Removing an embedding field:** if `remove_attribute` targets a field listed in `embedding_fields` and it is the last such field, semantic search is turned off before the reply and all vector index data (queue entries, the `{ns}_sparse_vector`, `{ns}_dense_vector` and `{ns}_sparse_vector_meta` companion namespaces, and the store's partition in `{ns}_ivf_centres`, `{ns}_ivf_postings` and `{ns}_ivf_journal`) is removed by a `vector_cleanup` job. The reply is then `202 Accepted` with the job, as for `DELETE /stores/{ns}/indices/vector`.

**Add an attribute:**

```bash
curl -X PATCH http://localhost:8080/stores/users/schema \
  -H 'Content-Type: application/json' \
  -d '{"op": "add_attribute", "name": "email", "attr_type": "str", "description": "contact email"}'
# → 204 No Content
```

**Update an attribute:**

```bash
curl -X PATCH http://localhost:8080/stores/users/schema \
  -H 'Content-Type: application/json' \
  -d '{"op": "update_attribute", "name": "email", "attr_type": "str", "description": "primary email"}'
# → 204 No Content
```

**Remove an attribute:**

```bash
curl -X PATCH http://localhost:8080/stores/users/schema \
  -H 'Content-Type: application/json' \
  -d '{"op": "remove_attribute", "name": "email"}'
# → 204 No Content
```

**Add an embedding attribute (enable the vector index):** declares a `str`
attribute that feeds the namespace's vector index and turns on semantic search.

```bash
curl -X PATCH http://localhost:8080/stores/users/schema \
  -H 'Content-Type: application/json' \
  -d '{"op": "add_embedding_attribute", "name": "bio", "description": "embedded text"}'
# → 204 No Content
```

A namespace has **at most one vector index**. Once semantic search is enabled,
this op returns **`409 Conflict`** (`SemanticSearchAlreadyEnabled`) — drop the
vector index first (`DELETE /stores/{ns}/indices/vector`) before re-adding.

**Enable the vector index over multiple fields:** `add_embedding_attribute` only
adds one field. To create a multi-field vector index after the store exists, use
`enable_vector_index` with the full field list in a single call (valid only when
no vector index is present):

```bash
curl -X PATCH http://localhost:8080/stores/users/schema \
  -H 'Content-Type: application/json' \
  -d '{"op": "enable_vector_index", "fields": ["bio", "headline"]}'
# → 204 No Content
```

So the post-create workflow to **change which fields are embedded** is: drop the
vector index (`DELETE /stores/{ns}/indices/vector` — data is preserved) then
`enable_vector_index` with the new field set. A field that is already a `str`
attribute (as the old embedding fields are after the drop) becomes an
embedding field; any other name is added as a `str` attribute. The enable seeds
the store's partition, then saves the schema (a `vector_enable` job; the reply
comes when it is done). It returns `409`
if a vector index already exists or the previous one is still being removed (its
`vector_cleanup` job runs), and
`400` if `fields` is empty, contains
duplicates, or names an index field or an attribute of another type.

**Change search or partition settings:** once semantic search is enabled, the
store owns its search settings (`vector_index.search`) and the settings that
shape its partition (`vector_index.maintenance`). `update_vector_search` changes
either or both; settings you leave out keep their current values. It works on
KV stores as well as document stores, takes effect on later searches, splits and
merges, and re-embeds nothing.

```bash
curl -X PATCH http://localhost:8080/stores/users/schema \
  -H 'Content-Type: application/json' \
  -d '{"op": "update_vector_search",
       "search": {"max_probes": 200, "top_k": 20},
       "maintenance": {"target_posting_size": 256}}'
# → 204 No Content
```

`search` accepts `max_probes` (postings, or clusters, a search reads first: its
nearest this many), `min_probes` (a floor for requests that lower `max_probes`),
`first_pass_top_k`, `top_k`, `probe_strategy` (`adaptive`: read on past
`max_probes` until the first pass has `first_pass_top_k` documents; `fixed`:
stop there), `probe_ceiling` (the most postings an adaptive search reads),
`filter_strategy` (how a filtered search applies its predicate: `auto`,
`exact` or `inline`, below) and `chunk_weight` (the share of the final score
that comes from a document's best chunk, 0 to 1);
`maintenance` accepts `target_posting_size`, `reassign_range`, `merge_ratio`,
`skip_uncertain_moves`, `split_samples`, `split_init_trials`, `split_max_iters`
and `split_lambda_factor`. What each one does, its default and its allowed range
are in [Semantic-Search-Architecture.md §3.6](../minnal_db/src/semantic_search/docs/Semantic-Search-Architecture.md#36-parameters).
The embedding model, dimension, chunking and Pass-1 code width
(`quantisation.pass1_bits`) are fixed once semantic search is enabled and cannot
be changed here. A value out of range returns `400`; a store
without semantic search returns `422`. Read the current values with
`GET /stores/{ns}/schema`.

| `op` value                | Required fields          |
|---------------------------|--------------------------|
| `add_attribute`           | `name`, `attr_type`      |
| `update_attribute`        | `name`, `attr_type`      |
| `remove_attribute`        | `name`                   |
| `add_embedding_attribute` | `name`                   |
| `enable_vector_index`     | `fields` (non-empty); optional `vector_index` |
| `update_vector_search`    | `search` and/or `maintenance` |

`add_attribute`, `update_attribute` and `add_embedding_attribute` accept an optional `"description"` string, and the first two an optional `"list"` flag (default `false`; an update sets it to what the request says).

---

### Index management

These endpoints add and drop the secondary indices that make predicate queries fast, including the vector index that powers semantic search. Each runs as an [index job](#store-states-and-index-jobs) and returns `202 Accepted` with the job's name, `{"namespace", "job", "state"}`; follow it with [`GET /admin/stores/{ns}/jobs`](#get-adminstoresnsjobs) or the [admin progress endpoints](#admin-indices-api).

#### `GET /stores/{ns}/indices`

The store's field-index builds (each field's latest, running or ended, and the builds a running `reindex-all` has still to do) and its latest vector reindex, with their progress.

```bash
curl http://localhost:8080/stores/users/indices
```

Returns an array of build-progress entries, in the same shape as `attribute_builds` in [`GET /admin/indices/progress`](#get-adminindicesprogress), read from the jobs' records, so it survives a restart. Use `GET /admin/indices/{ns}/progress` for the monitoring view that also includes the vector queue.

---

#### `POST /stores/{ns}/indices`

Add a new field index, as a `field_build` job. The job activates the index moments after the reply: from then on writes are indexed as they happen, the job indexes the documents already stored, and the index is listed in the store's schema. Until the build is complete, queries on the field list it in `degraded_fields`; one sent in the moment before the job activates the index gets `400` (`unknown field`).

```bash
curl -X POST http://localhost:8080/stores/users/indices \
  -H 'Content-Type: application/json' \
  -d '{"field": "country", "index_type": "str"}'
# → 202 Accepted  {"namespace":"users","job":"field_build:country","state":"index_maintenance"}
```

Returns `409 Conflict` if the field is already indexed, or while another job on the field or a `reindex-all` runs. Returns `400 Bad Request` (`TooManyIndices`) if the namespace is already at the **10-index limit** — the cap is enforced here, not just at create/import time. Monitor progress via `GET /admin/indices/{ns}/progress`.

---

#### `DELETE /stores/{ns}/indices/vector`

Turn semantic search off and remove all vector index data for the namespace, as a `vector_cleanup` job. Semantic search is off before the reply, so writes stop enqueueing embeddings at once.

```bash
curl -X DELETE http://localhost:8080/stores/users/indices/vector
# → 202 Accepted  {"namespace":"users","job":"vector_cleanup","state":"index_maintenance"}
```

Returns `409 Conflict` while another vector job of the store runs. Returns `422 Unprocessable Entity` if semantic search is not enabled for the namespace.

---

#### `DELETE /stores/{ns}/indices/{field}`

Drop a field index, as a `field_drop` job: the field is demoted to a plain attribute in the schema (its data stays in every document) and its index files are deleted.

```bash
curl -X DELETE http://localhost:8080/stores/users/indices/country
# → 202 Accepted  {"namespace":"users","job":"field_drop:country","state":"index_maintenance"}
```

Returns `404 Not Found` if the store does not exist or `{field}` is not an indexed field, and `409 Conflict` while the field's build or a `reindex-all` runs (cancel the build first).

---

### Document CRUD

All document endpoints accept the `{id}` path segment formatted according to the store's `key_type`:

| `key_type` | Example path segment |
|-----------|----------------------|
| `uuid`    | `550e8400-e29b-41d4-a716-446655440000` |
| `u64`     | `42` |
| `u128`    | `99999999999999999999` |
| `str`     | `acme-corp-2026`, `acme%20corp` (URL-encode spaces) |

---

#### `PUT /stores/{ns}/docs/{id}`

Insert or replace a document (upsert).

```bash
curl -X PUT "http://localhost:8080/stores/users/docs/1" \
  -H 'Content-Type: application/json' \
  -d '{"name": "Bob", "status": "inactive", "age": 25}'
# → 204 No Content
```

---

#### `GET /stores/{ns}/docs/{id}`

Retrieve a document by its primary key.

```bash
curl "http://localhost:8080/stores/users/docs/1"
# → {"name":"Bob","status":"inactive","age":25}
```

Returns `404 Not Found` if no document with that ID exists.

---

#### `DELETE /stores/{ns}/docs/{id}`

Delete a document. No-op if the document does not exist.

```bash
curl -X DELETE "http://localhost:8080/stores/users/docs/1"
# → 204 No Content
```

---

### Queries

There are two ways to retrieve documents beyond a single primary-key lookup: a **range scan** that walks documents in key order, and an **index predicate query** that returns the documents matching a boolean expression over indexed fields. (Semantic similarity search has its own section: [Semantic search (document stores)](#semantic-search-document-stores) below, and [KV semantic search](#kv-semantic-search) for KV stores.)

#### `GET /stores/{ns}/docs?start=&end=`

Range scan over documents in primary-key order. **Cursor-paginated** — each page
resolves only its own documents from the value log, so memory stays bounded
regardless of how many keys match.

| Parameter | Required | Description                                     |
|-----------|----------|-------------------------------------------------|
| `start`   | yes      | First key to include (inclusive)                |
| `end`     | no       | Last key to include (exclusive). Omit for open-ended scan |
| `limit`   | no       | Max documents per page (default: 20)            |
| `cursor`  | no       | Opaque token from a prior page's `next_cursor`; omit for the first page |

```bash
# u64 store — first page of documents with IDs 10 through 99
curl "http://localhost:8080/stores/orders/docs?start=10&end=100&limit=2"
```

```bash
# uuid store — scan from a given UUID to the end of the collection
curl "http://localhost:8080/stores/users/docs?start=00000000-0000-0000-0000-000000000000"
```

Response — a page of `{id, doc}` pairs ordered by key, plus `next_cursor`
(`null` when the scan is exhausted). To fetch the next page, pass the returned
`next_cursor` back as `cursor`:

```json
{
  "results": [
    {"id": 10, "doc": {"state": "shipped", "amount_usd": 50, "paid": true}},
    {"id": 11, "doc": {"state": "pending", "amount_usd": 20, "paid": false}}
  ],
  "next_cursor": "000000000000000c"
}
```

---

#### `GET /stores/{ns}/docs/prefix?prefix=`

Scan every document whose key starts with `prefix`. **Cursor-paginated**, same
response shape as the range scan.

The `prefix` format depends on the store's `key_type`, because it is a partial
key rather than a whole one:

| `key_type` | `prefix` format | Example |
|-----------|-----------------|---------|
| `str`     | plain UTF-8 string, at most 50 bytes | `prefix=acme-` |
| `uuid` / `u64` / `u128` | hex-encoded bytes, hyphens ignored, even length | `prefix=550e8400-e29b` |

A partial big-endian integer has no readable text form, which is why the
fixed-width types take hex; string keys are stored verbatim, so their prefix is
just the string. An empty `prefix` matches every document.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `prefix`  | yes      | Key prefix, formatted as above |
| `limit`   | no       | Max documents per page (default: 20) |
| `cursor`  | no       | Opaque token from a prior page's `next_cursor`; omit for the first page |

```bash
# str store — every document whose key starts with "acme-"
curl "http://localhost:8080/stores/slugs/docs/prefix?prefix=acme-"

# uuid store — every document whose UUID starts with those 6 bytes
curl "http://localhost:8080/stores/users/docs/prefix?prefix=550e8400-e29b"
```

---

#### `POST /stores/{ns}/query`

Query documents using an index predicate. Only indexed fields may appear in the predicate.

A write returns once it is durable; its field-index changes are applied a
moment later by a background worker: it waits
`scheduled_tasks.index_apply_delay_ms` (20 ms by default) after a write, so a
burst of writes is applied in one pass. A
query reads what the worker has applied, so one sent straight after a write may
not see it yet, as with semantic search. Each field's `apply_queue` in
[`GET /admin/indices/{ns}/health`](#get-adminindicesnshealth) shows how many
changes are waiting and how long the oldest has.

Offset-paginated (the bitmap index gives an exact `total` and random page access). Query params `page_no` / `page_size` (defaults 1 / 20) override the same-named body fields; `limit` is accepted as an alias for `page_size` (`page_size` wins if both are given).

```bash
curl -X POST "http://localhost:8080/stores/orders/query?limit=5" \
  -H 'Content-Type: application/json' \
  -d '{"predicate": "state = \"shipped\" AND paid = true"}'
```

Response — `{id, doc}` pairs plus the pagination envelope:

```json
{
  "results": [
    {"id": 10, "doc": {"state": "shipped", "amount_usd": 50, "paid": true}}
  ],
  "page_no": 1,
  "page_size": 5,
  "total": 1,
  "degraded_fields": []
}
```

`degraded_fields` names any index this predicate used whose results may be
incomplete: one known to be missing updates (for example after a crash that
outran the index's WAL retention — check
[`GET /admin/indices/{ns}/health`](#get-adminindicesnshealth) and repair the
field), or one still being built (after adding it, or during
[`reindex-all`](#post-adminindicesnsattributereindex-all) — it fills in as the
build progresses; see `GET /admin/indices/{ns}/progress`).

---

### Semantic search (document stores)

Two-pass ANN similarity search over the document vectors. Requires the store to
have been created with `semantic_search_enabled = true` and `embedding_fields`
set, and the external embedding service reachable. Because vector indexing is
[asynchronous](#semantic-search-async-vector-indexing), a document written moments
earlier may not be searchable yet. Candidates whose document has since been
deleted are dropped, so every hit resolves to a live document.

#### `POST /stores/{ns}/semantic-search`

Embed `query` and return the top-k most similar documents.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `query` | string | yes | Query text to embed and search |
| `top_k` | integer | no | Maximum number of candidates to return (default: the store's `search.top_k`) |
| `max_probes` | integer | no | Postings (clusters) the search reads first: its nearest this many, 1 to 4,096 (default: the store's `search.max_probes`) |
| `min_probes` | integer | no | A floor on postings read, for a request that lowers `max_probes` (default: the store's) |
| `first_pass_top_k` | integer | no | Candidates the first pass hands to the second, `top_k` to 10,000 (default: the store's) |
| `probe_strategy` | string | no | `"adaptive"` reads on past `max_probes` until the first pass has `first_pass_top_k` documents; `"fixed"` stops at `max_probes` (default: the store's, `adaptive` unless set) |
| `probe_ceiling` | integer | no | The most postings an adaptive search reads, `max_probes` to 4,096 (default: the store's) |
| `chunk_weight` | number | no | Share of the final score that comes from a document's best chunk, 0 to 1; 0 ranks by the whole document alone (default: the store's `search.chunk_weight`, 0 unless set) |
| `page_size` | integer | no | Page size (default: 20). Also accepts `limit` as a query-param alias; `page_size` wins if both are given. |
| `page_no` | integer | no | 1-based page number (default: 1) |

```bash
curl -X POST http://localhost:8080/stores/profiles/semantic-search \
  -H 'Content-Type: application/json' \
  -d '{"query": "senior engineer with distributed systems experience", "top_k": 5}'
```

Response — ranked highest-similarity first, plus the pagination envelope:

```json
{
  "results": [
    {
      "id": "550e8400-e29b-41d4-a716-446655440000",
      "dot_product": 0.94,
      "error_bound": 0.02,
      "document": {"name": "Alice", "status": "active", "bio": "…"}
    }
  ],
  "page_no": 1,
  "page_size": 20,
  "total": 1,
  "probe": {"strategy": "adaptive", "postings_read": 256, "entries_read": 25600,
            "waves": 1, "candidates": 25210, "complete": true}
}
```

| Field | Meaning |
|-------|---------|
| `id` | Document key, serialised according to the namespace's `key_type` |
| `dot_product` | The score results are ranked by: the document's estimated cosine similarity to the query (higher = more similar), averaged with its best chunk's when `chunk_weight` is above 0 |
| `error_bound` | Theoretical max deviation of the whole-document estimate from the true dot product; it does not cover the best chunk's part of the score |
| `document` | The stored document (never `null` — orphaned index entries are filtered out) |
| `probe` | How far the search read the index (below) |

The search reads the postings (clusters) nearest the query, then scores the
documents it found there; `first_pass_top_k` of them go on to the final
ranking. `probe` says how that went:

| `probe` field | Meaning |
|-------|---------|
| `strategy` | `adaptive` or `fixed`, as resolved for this request |
| `postings_read` | Postings read |
| `entries_read` | Entries those postings held (an entry is one document's chunks in one posting) |
| `waves` | Rounds of reading: 1 when the nearest `max_probes` postings held enough documents |
| `candidates` | Documents found, before the best `first_pass_top_k` were kept |
| `complete` | `false` when fewer than `first_pass_top_k` documents were found while unread postings could hold more: a `fixed` probe, or an adaptive one that reached `probe_ceiling` |

An adaptive search whose nearest `max_probes` postings hold too few documents
(long documents, or a request that lowers `max_probes`) reads the next-nearest
postings, in rounds sized from what the earlier rounds found, until it has
`first_pass_top_k` documents. When they already hold enough, it reads exactly
what a fixed search reads.

---

#### `POST /stores/{ns}/semantic-search/filtered`

Same as above, but only documents that also satisfy an index `predicate` are
eligible. The predicate uses the same [syntax](#predicate-syntax) as
`POST /stores/{ns}/query`, so only indexed fields may appear in it.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `query` | string | yes | Query text to embed and search |
| `predicate` | string | yes | Index predicate candidates must satisfy |
| `top_k` | integer | no | Maximum number of candidates to return (default: the store's `search.top_k`) |
| `max_probes` | integer | no | Postings (clusters) the search reads first: its nearest this many, 1 to 4,096 (default: the store's `search.max_probes`) |
| `min_probes` | integer | no | A floor on postings read, for a request that lowers `max_probes` (default: the store's) |
| `first_pass_top_k` | integer | no | Candidates the first pass hands to the second, `top_k` to 10,000 (default: the store's) |
| `probe_strategy` | string | no | `"adaptive"` reads on past `max_probes` until the first pass has `first_pass_top_k` documents; `"fixed"` stops at `max_probes` (default: the store's, `adaptive` unless set) |
| `probe_ceiling` | integer | no | The most postings an adaptive search reads, `max_probes` to 4,096 (default: the store's) |
| `chunk_weight` | number | no | Share of the final score that comes from a document's best chunk, 0 to 1; 0 ranks by the whole document alone (default: the store's `search.chunk_weight`, 0 unless set) |
| `filter_strategy` | string | no | `"auto"` chooses by estimated cost, `"exact"` scores every match, `"inline"` searches the index (default: the store's, `auto` unless set) |
| `page_size` | integer | no | Page size (default: 20). `limit` query param is an alias. |
| `page_no` | integer | no | 1-based page number (default: 1) |

```bash
curl -X POST http://localhost:8080/stores/profiles/semantic-search/filtered \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "senior engineer with distributed systems experience",
    "predicate": "status = \"active\""
  }'
```

A filtered search applies its predicate in one of two ways. The **exact**
path scores every matching document directly by its whole-document
embedding, so the results are the best matches there are, whatever postings
they are filed in. The **inline** path searches the index and checks the
predicate on each candidate it finds; an adaptive search counts only matching
documents, so it reads on until it has `first_pass_top_k` matches, however
far from the query they are filed.

When the predicate matches at most the store's `first_pass_top_k` documents
(default 1,000), the exact path is always taken. Above that, `filter_strategy`
decides. Under `auto` (the default) the store estimates what each path would
cost from the number of matches and the size of the index, and takes the
cheaper. If an inline search then finds the matches much sparser near the
query than estimated, it stops reading and scores every match instead.
`exact` and `inline` take that path whatever it costs.

The response has the same shape as the unfiltered endpoint, plus
`degraded_fields` as in [`POST /stores/{ns}/query`](#post-storesnsquery), and
`filter`, how the predicate was applied, for example
`{"strategy": "exact", "matches": 12}`:

| `strategy` | Meaning | `probe` |
|---|---|---|
| `exact` | every match was scored | `null`: no posting was read |
| `inline` | the predicate was checked on each document the index search found | what the search read |
| `inline_then_exact` | the index search found the matches too sparse and every match was scored instead | what the search read before it handed over |

---

### KV store creation

Listing, dropping, and fetching a KV store's schema all use the unified
[Store lifecycle](#store-lifecycle) endpoints (`GET /stores`, `DELETE
/stores/{ns}`, `GET /stores/{ns}/schema`) — they resolve the kind from the
stored schema. Creating one is the same `POST /stores`, with `store_type: "kv"`.
A KV store fixes its key and value types at creation and has no field indices —
see the [KV store concept](#kv-store-concept) for the available type
combinations.

**Request body (KV store, `store_type: "kv"`):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `store_type` | `"kv"` | yes | Selects a KV store |
| `namespace` | string | yes | Unique name (`[a-zA-Z0-9_-]+`) |
| `key_type` | `str` / `int` | yes | Key type |
| `value_type` | `str` / `int` / `f32` / `vec_f32` | yes | Value type |
| `semantic_search_enabled` | bool | no | Enable ANN search (requires `value_type = str`) |

```bash
curl -X POST http://localhost:8080/stores \
  -H 'Content-Type: application/json' \
  -d '{"namespace": "session-cache", "store_type": "kv", "key_type": "str", "value_type": "str"}'
# → 202 Accepted

# With semantic search
curl -X POST http://localhost:8080/stores \
  -H 'Content-Type: application/json' \
  -d '{
    "namespace": "product-descriptions",
    "store_type": "kv",
    "key_type": "str",
    "value_type": "str",
    "semantic_search_enabled": true
  }'
# → 202 Accepted
```

Returns `409 Conflict` if a store with that namespace already exists (doc or KV).

---

### KV CRUD

All KV endpoints use `{key}` as a URL path segment. The segment is interpreted according to the store's `key_type`:

| `key_type` | Example path segment |
|-----------|----------------------|
| `str` | `user-42`, `hello world` (URL-encode spaces) |
| `int` | `42`, `-100` |

The request / response body is a raw JSON value matching `value_type`:

| `value_type` | Example body |
|-------------|-------------|
| `str` | `"hello"` |
| `int` | `42` |
| `f32` | `3.14` |
| `vec_f32` | `[1.0, -0.5, 0.25]` |

---

#### `PUT /stores/{ns}/kv/{key}`

Insert or replace a value (upsert). When `semantic_search_enabled = true` the value text is enqueued for async embedding — the request returns immediately and the vector index is updated in the background.

```bash
curl -X PUT http://localhost:8080/stores/session-cache/kv/user-42 \
  -H 'Content-Type: application/json' \
  -d '"eyJhbGciOiJIUzI1NiJ9..."'
# → 204 No Content

# vec_f32 example
curl -X PUT http://localhost:8080/stores/embeddings/kv/doc-1 \
  -H 'Content-Type: application/json' \
  -d '[0.12, -0.45, 0.89]'
# → 204 No Content
```

---

#### `GET /stores/{ns}/kv/{key}`

Retrieve a value by key. Returns the value as a JSON body.

```bash
curl http://localhost:8080/stores/session-cache/kv/user-42
# → "eyJhbGciOiJIUzI1NiJ9..."
```

Returns `404 Not Found` if the key does not exist.

---

#### `DELETE /stores/{ns}/kv/{key}`

Delete a key. No-op if the key does not exist. Also removes the companion vector index entry when semantic search is enabled.

```bash
curl -X DELETE http://localhost:8080/stores/session-cache/kv/user-42
# → 204 No Content
```

---

### KV range scan

`GET /stores/{ns}/kv?start=&end=`

Scan all entries whose key falls in `[start, end)`, returned in ascending key
order. **Cursor-paginated** — each page resolves only its own values, so memory
stays bounded regardless of how many keys match.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `start` | yes | First key to include (inclusive). Format matches the store's `key_type`: a plain string for `str`, a decimal integer for `int`. |
| `end` | no | Last key to include (exclusive). Omit for an open-ended scan to the last key. |
| `limit` | no | Max entries per page (default: 20) |
| `cursor` | no | Opaque token from a prior page's `next_cursor`; omit for the first page. |

```bash
# str key store — scan all sessions for users with IDs "user-10" through "user-20"
curl "http://localhost:8080/stores/session-cache/kv?start=user-10&end=user-21"

# int key store — fetch entries with keys 100 through 199
curl "http://localhost:8080/stores/counters/kv?start=100&end=200"

# first page of 50, then follow next_cursor for the next page
curl "http://localhost:8080/stores/session-cache/kv?start=user-&limit=50"
curl "http://localhost:8080/stores/session-cache/kv?start=user-&limit=50&cursor=757365722d3530"
```

Response — a page of `{key, value}` pairs ordered by key, plus `next_cursor`
(`null` when the scan is exhausted). Pass it back as `cursor` for the next page:

```json
{
  "results": [
    {"key": "user-10", "value": "eyJhbGciOiJIUzI1NiJ9..."},
    {"key": "user-11", "value": "eyJhbGciOiJIUzI1NiJ9..."}
  ],
  "next_cursor": "757365722d3132"
}
```

`key` is rendered as a JSON string for `key_type = str` and a JSON number for `key_type = int`. `value` matches the store's `value_type`.

---

### KV prefix scan

`GET /stores/{ns}/kv/prefix?prefix=`

Scan all entries whose key starts with `prefix`. Most useful for `key_type = str` stores where keys share a common string prefix (e.g. `"user-"` to find all user entries).

For `key_type = int`, `prefix` is parsed as a decimal integer and serialised as its 8-byte key encoding — this matches only the exact key and is rarely more useful than a point lookup; use range scan for numeric key ranges instead.

Results are returned in ascending key order. **Cursor-paginated** like the range
scan — each page resolves only its own values.

| Parameter | Required | Description |
|-----------|----------|-------------|
| `prefix` | yes | Key prefix. Plain UTF-8 string for `key_type = str`; decimal integer for `key_type = int`. |
| `limit` | no | Max entries per page (default: 20) |
| `cursor` | no | Opaque token from a prior page's `next_cursor`; omit for the first page. |

```bash
# Find all session-cache entries whose key starts with "user-"
curl "http://localhost:8080/stores/session-cache/kv/prefix?prefix=user-"

# Paginate through a large prefix result set via next_cursor
curl "http://localhost:8080/stores/session-cache/kv/prefix?prefix=user-&limit=100"
curl "http://localhost:8080/stores/session-cache/kv/prefix?prefix=user-&limit=100&cursor=757365722d393939"
```

Response — same format as range scan:

```json
{
  "results": [
    {"key": "user-10",  "value": "eyJhbGciOiJIUzI1NiJ9..."},
    {"key": "user-42",  "value": "eyJhbGciOiJIUzI1NiJ9..."},
    {"key": "user-999", "value": "eyJhbGciOiJIUzI1NiJ9..."}
  ],
  "next_cursor": null
}
```

---

### KV semantic search

`POST /stores/{ns}/kv/semantic-search`

Requires `semantic_search_enabled = true` and `value_type = str` on the KV store. The stored string values are used as the text that was embedded at write time.

**Request body:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `query` | string | yes | Query text to embed and search |
| `top_k` | integer | no | Maximum number of candidates to return (default: the store's `search.top_k`) |
| `max_probes`, `min_probes`, `first_pass_top_k`, `probe_strategy`, `probe_ceiling`, `chunk_weight` | | no | As for [document stores](#post-storesnssemantic-search) |
| `page_size` | integer | no | Page size (default: 20). Also accepts `limit` as an alias (query param); `page_size` wins if both are given. |
| `page_no` | integer | no | 1-based page number (default: 1) |

```bash
curl -X POST http://localhost:8080/stores/product-descriptions/kv/semantic-search \
  -H 'Content-Type: application/json' \
  -d '{"query": "lightweight waterproof running shoes", "top_k": 5}'
```

Response:

```json
{
  "results": [
    {
      "key": "sku-1042",
      "dot_product": 0.93,
      "error_bound": 0.02,
      "value": "Ultra-light trail runner with waterproof membrane"
    }
  ],
  "page_no": 1,
  "page_size": 20,
  "total": 1,
  "probe": {"strategy": "adaptive", "postings_read": 12, "entries_read": 1180,
            "waves": 1, "candidates": 1180, "complete": true}
}
```

| Field | Meaning |
|-------|---------|
| `key` | The key, serialised as a JSON string or number according to `key_type` |
| `dot_product` | The score results are ranked by, as for [document stores](#post-storesnssemantic-search) |
| `error_bound` | Theoretical max deviation of the whole-document estimate from the true dot product |
| `value` | The stored value. Keys deleted since they were indexed are left out of the results. |
| `probe` | How far the search read the index, as for [document stores](#post-storesnssemantic-search) |

---

### Admin Stores API

Schema export / import for backup and for migrating a namespace definition between deployments. The exported file is the schema only — it does **not** include documents or values. Importing creates an empty store; reload the data separately (e.g. via the [bulk loader](#bulk-loading-data) or the CRUD endpoints).

#### `GET /admin/stores/{ns}/schema/export`

Download a store's schema as a JSON file attachment (`Content-Disposition: attachment; filename="{ns}-schema.json"`). Works for both kinds — the kind is resolved from the stored schema, and the exported JSON carries its `store_type`.

```bash
curl -OJ http://localhost:8080/admin/stores/users/schema/export
# → writes users-schema.json
```

Returns `404 Not Found` if the namespace does not exist.

---

#### `POST /admin/stores/import`

Create a store from a previously exported schema. The payload's `store_type` selects the kind (doc or KV); the internal `ns_id` is stripped and reassigned, so an exported schema can be imported into a fresh deployment. Equivalent to `POST /stores` with the schema body.

```bash
curl -X POST http://localhost:8080/admin/stores/import \
  -H 'Content-Type: application/json' \
  --data-binary @users-schema.json
# → 202 Accepted
```

Returns `409 Conflict` if a store with that namespace already exists.

---

#### `GET /admin/stores/{ns}/row-count`

Number of documents in a doc-store namespace.

```bash
curl http://localhost:8080/admin/stores/users/row-count
```

```json
{ "namespace": "users", "count": 1280 }
```

---

### Index jobs and the lifecycle audit log

What each store's [index jobs](#store-states-and-index-jobs) are doing, and
what has happened to every store. A job is named by its kind, and a field job
by its field too: `field_build:country`, `reindex_all`, `vector_cleanup`.

#### `GET /admin/stores/{ns}/jobs`

The store's state and its jobs with a record: for each kind (and field), its
latest run, running or ended. `progress` is the job's own: a build's `total`,
`indexed` and resume point, a vector reindex's `enqueued`, and so on.

```bash
curl http://localhost:8080/admin/stores/users/jobs
```
```json
{
  "namespace": "users",
  "state": "index_maintenance",
  "jobs": [
    {
      "job": "field_build:country",
      "status": "running",
      "subject": "country",
      "started_at_ms": 1794128639000,
      "updated_at_ms": 1794128641000,
      "error": null,
      "progress": {"spec": {"field": "country", "index_type": "str"}, "total": 50000, "indexed": 12000, "resume_after_hex": "0000000000002ee0"}
    }
  ]
}
```

`status` is `running`, `cancelling`, `complete`, `failed` or `cancelled`.
Returns `404` for no store.

---

#### `GET /admin/jobs`

Every store's running jobs, each with its `namespace` and the fields above.

```bash
curl http://localhost:8080/admin/jobs
```

---

#### `DELETE /admin/stores/{ns}/jobs/{job}`

Ask a running job to stop. It stops at its next batch, undoes its work, and is
recorded `cancelled`; a store with no other job goes back to `created`.

```bash
curl -X DELETE http://localhost:8080/admin/stores/users/jobs/field_build:country
# → 202 Accepted  {"namespace":"users","job":"field_build:country","status":"cancelling"}
```

Returns `404` for no running job of that name, and `409` for one that cannot
be stopped part-way (`field_drop`, `reindex_all`, `vector_cleanup`).

---

#### `GET /admin/lifecycle/audit`

The lifecycle audit log, newest first: every store's creation and drop, every
index job's start, cancel and end, work a restart picked up again, and every
create or drop the governor gave up on. It outlives the stores it describes:
a dropped store's history stays until it expires (`[lifecycle]
audit_retention_days`, default 30).

| Query | Default | Meaning |
|---|---|---|
| `namespace` | all | One store's records only |
| `limit` | 100 | Records per page (at most 1,000) |
| `cursor` | — | The `next_cursor` of the page before |

```bash
curl 'http://localhost:8080/admin/lifecycle/audit?namespace=users&limit=3'
```
```json
{
  "results": [
    {"at_ms": 1794128650000, "namespace": "users", "event": "job_completed", "job": "field_build", "subject": "country"},
    {"at_ms": 1794128639000, "namespace": "users", "event": "job_started", "job": "field_build", "subject": "country"},
    {"at_ms": 1794128600000, "namespace": "users", "event": "created"}
  ],
  "next_cursor": "fffffe5e3c1d2b47ffaa01c3e95b0e11"
}
```

`event` is one of `creating`, `created`, `deleting`, `deleted`, `job_started`,
`job_cancel_requested`, `job_completed`, `job_failed` (with the error in
`detail`), `job_cancelled`, `job_withdrawn` (a job taken back before any of
its work ran, because the request that started it was refused; the reason in
`detail`), `resumed` (a create, drop or job a restart found part-way),
`task_parked` (a create or drop given up on; the store stays as it is until
the server restarts, though a store whose create was given up on can be
dropped) and `governor_stopped`. `next_cursor` is `null`
on the last page; a filtered page can come back short with a cursor to go on
from. Returns `400` for a malformed cursor.

A record is written just after the change it describes, so a crash between
the two loses that record: a job can show `complete` in
[`GET /admin/stores/{ns}/jobs`](#get-adminstoresnsjobs) with no
`job_completed` here. The store's state and its jobs are the truth; this log
is their history.

---

### Operational & Storage Metrics

This is a consolidated reference for everything reported by the metrics/diagnostic
endpoints under `/admin/storage`, with a **"survives restart?"** column for each
value. There are two distinct kinds:

- **Operational metrics** (`GET /admin/storage/ops-metrics`) — runtime counters of
  *what the engine is doing* (throughput, read-path efficiency, compaction/GC
  activity). They are in-memory `AtomicU64`s, **not persisted** — every restart
  starts them at zero. Cumulative since process start. Recorded **per namespace** and also available broken out via
  `GET /admin/storage/ops-metrics/by-namespace` and
  `GET /admin/storage/stores/{ns}/ops-metrics` (see below). Their rates over
  time come from the metrics history (next item).
- **Metrics history** (`GET /admin/metrics/history`) — the same counters, plus
  each operation's latency and a few gauges, sampled every
  `[metrics] sample_interval_secs` (10 s) and kept in the system namespace
  `system_metrics` for `retention_hours` (24 h). It answers with rates per
  second and latency percentiles over a window, and **survives restarts**:
  each run of the server is listed, and no rate spans a restart. See
  [Metrics history](#metrics-history--get-adminmetricshistory) below.
- **Storage metrics** (the other `/admin/storage/*` GET endpoints) — structural
  snapshots of *how big the engine is* and *how much dead space it holds*. These
  are **recomputed from on-disk state** (WAL metadata, the LSM's SSTable files, value-log
  metadata, index blob stores) on every request, so a restart does not reset them
  — they reflect whatever is durably on disk.

**"Survives restart?" legend:** **No** = in-memory only, zero at process start.
**Yes** = read/derived from persisted on-disk state, so unaffected by a restart.

#### Endpoint overview

| Endpoint | Kind | Survives restart? |
|----------|------|-------------------|
| `GET /admin/storage/ops-metrics` | Runtime counters | **No** (see startup-repopulation note) |
| `GET /admin/metrics/history` | Rates and latencies from stored samples | **Yes** (kept `retention_hours`; a crash loses the last minute) |
| `GET /admin/storage/health` | Liveness / uptime | `uptime_s` **No**; `status` n/a |
| `GET /admin/storage/stats` | Value-log aggregate | **Yes** |
| `GET /admin/storage/wal` | WAL metadata | **Yes** |
| `GET /admin/storage/vector-index-wal` | Vector index WAL state | **Yes** |
| `GET /admin/storage/lsm` | LSM manifest | **Yes** (except `in_memory.*` → **No**) |
| `GET /admin/storage/value-log` | Value-log per shard | **Yes** |
| `GET /admin/storage/value-log/{ns}/segments` | Value-log per segment | **Yes** |
| `GET /admin/storage/index-waste` | Field-index dead space | **Yes** (derived from on-disk state, not a stored counter) |
| `GET /admin/storage/namespaces` | Registry + schema | **Yes** |
| `GET /admin/storage/namespaces/physical` | Physical engine namespaces | **Yes** |
| `GET /admin/storage/stores/{ns}/kv-meta` | Per-ns LSM+value-log (doc or KV) | **Yes** (except `in_memory.*`) |
| `GET /admin/storage/system/stores` | System namespaces | **Yes** |
| `GET /admin/storage/system/stores/{ns}/meta` | One system store | **Yes** (except `in_memory.*`) |

#### Operational metrics — `GET /admin/storage/ops-metrics`

All counters below are **in-memory and reset to zero on restart**. They are grouped
in the response under `reads`, `lsm_lookups`, `writes`, `compaction`, `gc`,
`vector_index_wal` and `index_overlay`, plus a top-level `uptime_s`.

| Field | Group | Meaning | Survives restart? |
|-------|-------|---------|-------------------|
| `uptime_s` | (top) | Seconds since the server process started | **No** |
| `reads` | reads | User-facing point reads (`GET` by key) | **No** |
| `read_hits` | reads | Reads that found a live value | **No** |
| `read_misses` | reads | Reads that found nothing (absent/tombstoned) | **No** |
| `read_hit_ratio` | reads | `read_hits / reads` (derived) | **No** |
| `scans` | reads | Multi-key scans (range/prefix) executed | **No** |
| `scan_rows` | reads | Total rows returned across all scans | **No** |
| `lookups` | lsm_lookups | LSM point lookups (≥ `reads` — also counts GC-validation reads and WAL-replay probes) | **No** |
| `fast_path_hits` | lsm_lookups | Lookups answered by the active memtable (no lower layer read) | **No** |
| `fast_path_hit_ratio` | lsm_lookups | `fast_path_hits / lookups` (derived) | **No** |
| `l0_probes` | lsm_lookups | Lookups that scanned at least one L0 SSTable | **No** |
| `l1_probes` | lsm_lookups | Lookups that scanned the L1 SSTable (not bloom-rejected) | **No** |
| `bloom_rejects` | lsm_lookups | L1 lookups short-circuited by the bloom filter ("definitely absent") | **No** |
| `l0_bloom_rejects` | lsm_lookups | L0 files a lookup skipped unread: key outside the file's key range, or its bloom filter says "definitely absent" | **No** |
| `sparse_hint_rejects` | lsm_lookups | Lookups whose sparse-index hint failed validation, so the scan restarted from the top of the file. Answers stay correct but slow. Expect it only briefly for L1 during a compaction; a steady rate means the index offsets disagree with the files | **No** |
| `puts` | writes | WAL-backed upserts applied | **No** |
| `deletes` | writes | WAL-backed deletes applied | **No** |
| `no_wal_puts` | writes | Upserts written bypassing every log (`skip_wal`, the query-embedding cache, embed-queue updates written by a no-WAL merge). Vector payloads and partition maintenance's writes are not counted here: they go to the vector index WAL (`vector_index_wal.appends`) | **No** |
| `no_wal_deletes` | writes | Deletes written bypassing every log: mostly the vector worker removing finished entries from the embed queue (a no-WAL merge), plus `delete_no_wal` callers | **No** |
| `wal_bytes_appended` | writes | Total bytes appended to the WAL | **No** |
| `wal_writes` | writes | WAL-backed writes; each returned once a WAL fsync covered it | **No** |
| `wal_commit_rounds` | writes | Main-WAL fsyncs issued by commit rounds (engine-wide only). Concurrent writes share one, so this is the WAL's durability cost | **No** |
| `wal_commit_writes` | writes | Writes those rounds covered (engine-wide only) | **No** |
| `writes_per_commit_round` | writes | `wal_commit_writes / wal_commit_rounds`: writes covered by one fsync on average; `null` before the first round | **No** |
| `apply_failures` | writes | In-memory applies that failed after retry (data still durable in WAL) | **No** |
| `index_changes_queued` | field index | Field-index changes writes queued (one per field a write changed) | **No** |
| `index_changes_applied_by_worker` | field index | Queued changes the field-index worker applied | **No** |
| `index_changes_applied_by_writers` | field index | Queued changes writers applied themselves (queue past its cap, or no worker running); a steady rate means the worker cannot keep up | **No** |
| `index_changes_applied_by_barriers` | field index | Queued changes the index checkpoint or `sync_field_indexes` applied | **No** |
| `index_apply_batches` | field index | Batches the field-index worker applied, one per hold of a field's lock | **No** |
| `memtable_flushes` | compaction | Memtable → L0 SSTable flushes | **No** |
| `l0_l1_compactions` | compaction | L0 → L1 compactions run | **No** |
| `compaction_bytes_merged` | compaction | Total bytes merged during compactions | **No** |
| `compaction_duration_ms` | compaction | Cumulative time spent compacting (ms) | **No** |
| `vlog_gc_runs` | gc | Value-log GC passes run | **No** |
| `vlog_gc_duration_ms` | gc | Cumulative value-log GC time (ms) | **No** |
| `wal_gc_runs` | gc | WAL GC passes run | **No** |
| `wal_segments_deleted` | gc | WAL segments reclaimed by GC | **No** |
| `appends` | vector_index_wal | Records appended to the vector index WAL | **No** |
| `bytes_appended` | vector_index_wal | Bytes appended to it, frames included | **No** |
| `fsyncs` | vector_index_wal | Its fsyncs: one per batch of vector writes made durable (the vector worker's, or a partition-maintenance batch), or per memtable flush that found records not yet durable | **No** |
| `flush_syncs` | vector_index_wal | Syncs a memtable flush asked for before writing its L0 files, because its namespace had records not yet durable in the log (so an L0 file never holds a write the log could lose). Usually far fewer than `fsyncs` | **No** |
| `appends_per_fsync` | vector_index_wal | `appends / fsyncs` (derived): records made durable per fsync. `null` before the first fsync | **No** |
| `gc_runs` | vector_index_wal | Its GC passes: WAL GC ticks that found a segment wholly below the retired cut to delete | **No** |
| `segments_deleted` | vector_index_wal | Its segments deleted by GC | **No** |
| `pin_flushes` | vector_index_wal | WAL GC tick flushes (each a seal) of a namespace that held the retired cut back | **No** |
| `records_replayed` | vector_index_wal | Records replayed into memtables when the server started | **No** |
| `records_skipped` | vector_index_wal | Records not replayed at start because their namespace had been dropped | **No** |
| `used_bytes` | index_overlay | Bytes the field-index write buffers hold now: changes made since the last index checkpoint, across every field | **No** |
| `peak_bytes` | index_overlay | Highest `used_bytes` since startup | **No** |
| `soft_limit_bytes` / `hard_limit_bytes` | index_overlay | `thresholds.index_overlay_soft_bytes` / `index_overlay_hard_bytes` | n/a (config) |
| `soft_crossings` | index_overlay | Times `used_bytes` rose past the soft limit, each asking for an early index checkpoint | **No** |
| `hard_spills` | index_overlay | Writes that found `used_bytes` over the hard limit and wrote their field's buffer out before returning (two fsyncs each). A steady rate means the hard limit is too small for the write rate | **No** |
| `hard_spill_micros` | index_overlay | Total time those writes spent writing their buffers out | **No** |

> **Startup-repopulation note.** Although these counters start at zero, they are
> wired in *before* recovery, so the work the engine does on the way up bumps some
> of them before any user request arrives — they are **regenerated, not persisted**.
> In particular WAL replay does one `lsm.get` per replayed entry (bumping
> `lookups`), and the vector worker's first pass over what a crash left queued
> writes through the normal write path (bumping `puts` / `wal_writes` /
> `wal_bytes_appended`). So
> a non-zero reading right after a restart is expected and reflects startup
> activity, not pre-restart totals — `lookups` in particular jumps with the size of
> the WAL replay. Vector-search corruption counters
> ([`/admin/indices/vector/corruption-metrics`](#get-adminindicesvectorcorruption-metrics))
> follow the same in-memory, reset-on-restart model.

**Per-namespace breakdown.** Every counter is recorded per namespace; the engine
view above is their sum plus a small global instance (the WAL-GC and
`vector_index_wal` counters, which belong to the two shared logs, and a fold of
every dropped namespace's final totals so the engine aggregate stays monotonic). Two endpoints expose the breakdown, both
returning the same grouped shape as the engine endpoint:

- `GET /admin/storage/stores/{ns}/ops-metrics` — one namespace's counters (`404`
  if the namespace does not exist). Its `gc.wal_gc_runs` / `gc.wal_segments_deleted`
  and `vector_index_wal` counters are always `0` — both logs are engine-global and
  reported only by the engine endpoint.
- `GET /admin/storage/ops-metrics/by-namespace` — an array of `{namespace, reads,
  lsm_lookups, writes, compaction, gc, vector_index_wal}` objects, one per live namespace (no
  `uptime_s`).

Neither per-namespace view has `index_overlay`: the write-buffer budget is shared
by every field of every namespace.

#### Metrics history — `GET /admin/metrics/history`

The counters above are running totals, so on their own they say how much work
was done since the server started, not how fast it is being done now. The
server therefore samples them: every `sample_interval_secs` (default 10 s) the
metrics recorder takes a **sample** of the whole engine and of every store and
writes it to the system namespace `system_metrics`, where it is kept for
`retention_hours` (default 24 h; both are in the `[metrics]` table of the config
file). The history endpoints subtract consecutive samples into per-second
rates and latency percentiles.

| Endpoint | What it covers |
|----------|----------------|
| `GET /admin/metrics/history?window_s=3600` | The whole engine: every store and the system namespaces |
| `GET /admin/metrics/stores/{ns}/history?window_s=3600` | One store, its vector-index namespaces included (`404` for an unknown store) |

`window_s` is how far back to read (default 3,600, at most the retention). The
answer holds one list per metric with a value per **point**; a point covers the
time between two samples, at least `step_ms` long. The step grows with the
window, so any window comes back as at most 360 points.

```json
{
  "now_ms": 1795901107915,
  "window_ms": 60000,
  "sample_interval_ms": 2000,
  "started_at_ms": 1795901054985,
  "step_ms": 2000,
  "at_ms":   [1795901048135, 1795901059014],
  "span_ms": [2000, 4000],
  "rates":  { "puts": [0.0, 10.0] },
  "gauges": { "vector_queue_depth": [0, 0] },
  "operations": {
    "get": {
      "per_second": [0.0, 12.5], "errors_per_second": [0.0, 0.0],
      "mean_ms": [null, 0.101], "p50_ms": [null, 0.078], "p95_ms": [null, 0.219], "p99_ms": [null, 0.304],
      "window": { "count": 125, "errors": 0, "mean_ms": 0.096, "p50_ms": 0.079, "p95_ms": 0.216, "p99_ms": 0.3 }
    }
  },
  "runs": [
    { "started_at_ms": 1795900898096, "first_sample_ms": 1795901046135, "last_sample_ms": 1795901048135 },
    { "started_at_ms": 1795901054985, "first_sample_ms": 1795901055014, "last_sample_ms": 1795901107013 }
  ]
}
```

- `at_ms` is when each point ends and `span_ms` how long it covers.
- `rates` has every counter of the ops-metrics endpoints, per second, for
  counters that moved in the window. Counter names are the ops-metrics
  field names (`puts`, `scans`, `wal_commit_rounds`, `vlog_gc_bytes_reclaimed`, …),
  plus `vector_sparse_corrupt_skipped` and `vector_dense_corrupt_skipped`.
- `gauges` are values read at each sample: `vector_queue_depth` (documents waiting
  to be embedded), `field_index_pending` (field-index changes queued and not yet
  applied), and for the engine `index_overlay_bytes` and `stores`.
- `operations` covers every operation that ran: `get`, `put`, `delete`, `scan`
  (one page), `query` (a field-index query), `search`, `filtered_search`, and
  `embed` (the vector worker embedding one document). Each is timed inside the
  doc store, so the figure leaves out HTTP and JSON. A failed operation counts in
  `errors_per_second`. Latency is read from histograms with four buckets per
  doubling, so a percentile is within about 25% of the true value. `window`
  sums the whole window.
- `runs` lists each run of the server with samples in the window. The counters
  start again from zero at a restart, so a point never spans two runs: a new
  run is a restart, and the time between runs is time the server was down.

The samples skip the WAL. History is best-effort: a crash loses the samples not
yet flushed, at most about a minute's worth. The recorder's own writes show in
the engine's `no_wal_puts`.

#### Storage metrics — field reference

All fields below are **recomputed from on-disk state on every request** (survives
restart = **Yes**), except the explicitly-flagged in-memory ones.

**`GET /admin/storage/stats`** — engine-wide value-log aggregate:

| Field | Meaning |
|-------|---------|
| `namespaces` | Number of namespaces counted |
| `segment_count` | Value-log segment files across all namespaces and buckets |
| `disk_bytes` | Bytes those files occupy on disk |
| `live_bytes` | Bytes of records still referenced |
| `garbage_bytes` | Bytes of records that were overwritten or deleted, reclaimable by GC |
| `waste_ratio_pct` | `garbage / (live + garbage)` (%) |
| `total_gc_runs` | Value-log GC passes ever run (persisted in metadata) |
| `total_bytes_reclaimed` | Bytes ever reclaimed by value-log GC (persisted) |

**`GET /admin/storage/wal`** — the main WAL. Every entry below the **cut** is
already in an SSTable, so a restart replays only the bytes from the cut to the
tail, and WAL GC deletes segments wholly below the cut.

| Field | Meaning |
|-------|---------|
| `head`, `tail` | Positions `{segment_id, byte}` of the first entry still on disk and of the next write |
| `durable_tail` | Everything below it is fsynced (equal to `tail` whenever no write is waiting for its fsync) |
| `cut` | Every entry below this position is in an SSTable |
| `pending_bytes` | Bytes of entries from the cut to the tail: what a restart would replay |
| `segment_size` | Bytes each new WAL segment file is created at |
| `namespaces_ahead_of_cut[]` | `{namespace, safe_offset}` (`safe_offset` a position): namespaces whose writes are in SSTables past the cut; a restart skips their entries below `safe_offset` |
| `namespaces_holding_cut[]` | Namespaces with writes not yet in an SSTable; the slowest holds the cut, and the WAL GC tick flushes them |
| `total_gc_runs`, `total_bytes_reclaimed` | WAL GC activity (persisted) |
| `last_sequence` | Highest write sequence handed out as of the last metadata save (every flush and WAL GC pass saves it): a restart's sequence counter starts above it |
| `segments[]` | Each segment file on disk: `{segment_id, bytes, retired, pending_bytes}`. A segment is created at its full size, so `bytes` is that size whatever it holds; `retired` means wholly below the cut |
| `stopped` | `null` normally. After a failed fsync of the WAL, the error: every write is refused until the server restarts |

After creating a KV store and writing three keys to it (none flushed yet):

```json
{
  "head": {"segment_id": 0, "byte": 16},
  "tail": {"segment_id": 0, "byte": 396},
  "durable_tail": {"segment_id": 0, "byte": 396},
  "cut": {"segment_id": 0, "byte": 16},
  "pending_bytes": 380,
  "segment_size": 67108864,
  "namespaces_ahead_of_cut": [],
  "namespaces_holding_cut": ["session-cache", "system_schema"],
  "total_gc_runs": 0,
  "total_bytes_reclaimed": 0,
  "last_sequence": 0,
  "segments": [{"segment_id": 0, "bytes": 67108864, "retired": false, "pending_bytes": 380}],
  "stopped": null
}
```

Positions are `{segment_id, byte}` in both logs; a segment's records start at byte 16, after its header.

**`GET /admin/storage/vector-index-wal`** — the vector index WAL, the log the
vector worker writes its chunk and whole-document codes to, and partition
maintenance its per-document writes, so that one fsync per batch makes them
durable. One log per database (`<db_path>/vector_index_wal/`), shared by every
namespace. A
record is **retired** once the memtable holding its write has been flushed to
disk; restart replays only unretired records, and GC deletes segments that lie
wholly below the **retired cut**. Each namespace's replay starts at its own
`safe_offset`, which may be above the cut. Positions are `{segment_id, byte}`.

| Field | Meaning |
|-------|---------|
| `segments[]` | Every segment file, `{segment_id, bytes}`, oldest first. A segment is created at its full size (64 MiB), so `bytes` is that size whatever it holds |
| `segment_count`, `disk_bytes` | Number of segment files and their total size |
| `tail` | Where the next record goes |
| `durable_tail` | Everything below it is fsynced |
| `retired_cut` | Records below it are retired |
| `unretired_bytes` | Bytes of records at or above the retired cut (segment headers and end markers excluded): what a restart would replay |
| `last_sequence` | Highest write sequence of a record appended since the server started, or found then at or above the retired cut (0 if none) |
| `holding_cut[]` | Namespaces with records no flush has covered yet, `{namespace, safe_offset}`; the WAL GC tick flushes them (sealing the memtable even when it is empty), which releases them |
| `stopped` | `null` normally. After a failed fsync of the log, the error: the log then refuses appends and syncs until the server restarts, and vector indexing stops (documents stay queued) |

On a database whose vector worker has written nothing:

```json
{
  "segments": [{"segment_id": 0, "bytes": 67108864}],
  "segment_count": 1,
  "disk_bytes": 67108864,
  "tail": {"segment_id": 0, "byte": 16},
  "durable_tail": {"segment_id": 0, "byte": 16},
  "retired_cut": {"segment_id": 0, "byte": 0},
  "unretired_bytes": 0,
  "last_sequence": 0,
  "holding_cut": [],
  "stopped": null
}
```

**`GET /admin/storage/lsm`** — per-namespace LSM manifest, a list of each level's SSTable files built from what is on disk:

| Field | Meaning | Survives restart? |
|-------|---------|-------------------|
| `manifest_version`, `created_at_ms` | The response format's version, and when this snapshot was built | **Yes** |
| `level_count`, `total_entries`, `total_size_bytes` | Levels, key count, on-disk SSTable bytes | **Yes** |
| `levels[].buckets[].files[]` | Per-file `{path, created_at_ms, entry_count, size_bytes}` | **Yes** |
| `in_memory.memtable_entries` | Live active-memtable entry count | **No** |
| `in_memory.read_only_entries` / `read_only_count` | Sealed (read-only) memtable entries / count | **No** |
| `in_memory.compaction_in_progress` | Whether a compaction is running now | **No** |

**`GET /admin/storage/value-log`** — per-namespace, per-shard utilisation:

| Field | Meaning |
|-------|---------|
| `total_live_bytes`, `total_garbage_bytes`, `waste_ratio_pct`, `total_physical_bytes` | Namespace rollups across shards |
| `shards[].bucket` | Shard (bucket) id |
| `shards[].segment_count`, `sealed_segment_count` | Segment files in the shard, and how many are sealed (no longer appended to) |
| `shards[].active_segment_id`, `next_segment_id` | The segment being appended to, and the id the next new segment will get (ids are never reused) |
| `shards[].live_bytes`, `garbage_bytes`, `waste_ratio_pct` | Per-shard utilisation |
| `shards[].total_gc_runs`, `total_bytes_reclaimed` | Per-shard GC activity (persisted) |
| `shards[].physical_bytes` | Bytes the shard's segment files occupy on disk |
| `shards[].logical_bytes` | Record bytes (live + garbage), excluding each file's 16-byte header |
| `shards[].segments[]` | Per-segment breakdown, as below |

**`GET /admin/storage/value-log/{ns}/segments`** — per-segment garbage breakdown
for one namespace, showing which segments GC would collect next. It reads only
in-memory counters, so it is cheap:

| Field | Meaning |
|-------|---------|
| `shards[].bucket`, `segment_count` | Shard id and its number of segment files |
| `shards[].segments[].segment_id` | Segment id (monotonic, never reused) |
| `file_bytes` | Size of the segment file |
| `total_bytes`, `live_bytes`, `garbage_bytes`, `garbage_ratio_pct` | Record bytes in the segment, split into live and garbage |
| `sealed` | `false` for the active segment still being appended to; GC only collects sealed segments |

**`GET /admin/storage/index-waste`** — field-index dead space:

> **Derived, not a stored counter.** The waste ratios are **not** persisted
> figures — they are computed on demand from the field-index blob store
> (`waste_ratio = (logical_bytes − live_bytes) / logical_bytes`, where both inputs
> come from the on-disk `blobs.keys` header + slot table). Because those files are
> persisted, a restart reproduces the **identical** value (it "survives restart"),
> but unlike the ops-metrics counters there is no accumulated history: the ratio
> always reflects *current* dead space and reads back to ≈0 right after a
> compaction. `distinct_count` is likewise derived from the field's in-memory
> value→slot map, which is rebuilt from persisted state on open.

| Field | Meaning |
|-------|---------|
| `threshold` | Compaction threshold (fraction `0.0..1.0`) — config, not on-disk state |
| `namespaces[].fields[].bitmap_waste_ratio` | Reclaimable fraction of the bitmap blob store — *derived from on-disk state* (`null` if field still building) |
| `namespaces[].fields[].keymap_waste_ratio` | Reclaimable fraction of the keymap blob store — *derived from on-disk state* |
| `namespaces[].fields[].over_threshold` | True if either store has reached the threshold (compacted next checkpoint) |
| `namespaces[].fields[].distinct_count` | Distinct indexed values for the field — *derived from the rebuilt-on-open value map* |

The listing endpoints — `GET /admin/storage/namespaces`, `/namespaces/physical`,
`/stores/{ns}/kv-meta`, `/system/stores`, and
`/system/stores/{ns}/meta` — return registry/schema descriptors (names, `ns_id`,
key/value types, `semantic_search_enabled`, TTL config, indexed fields) plus, where
relevant, the same LSM/value-log blocks documented above. All are derived from the
persisted registry + on-disk state and so **survive restart** (their nested
`in_memory.*` LSM blocks, when present, are the only **No** values).

---

### Admin Storage API

Storage diagnostics and engine operations. Not intended for application traffic.

#### Quick reference

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `GET` | `/admin/storage/health` | `200` | Liveness probe — uptime in seconds |
| `GET` | `/admin/storage/stats` | `200` | Engine-wide value-log statistics |
| `GET` | `/admin/storage/ops-metrics` | `200` | Engine-wide operational counters since startup (reads/writes/lookups/compaction/GC) |
| `GET` | `/admin/storage/ops-metrics/by-namespace` | `200` | The same counters broken out per namespace |
| `GET` | `/admin/storage/stores/{ns}/ops-metrics` | `200` | Operational counters for one namespace |
| `GET` | `/admin/metrics/history` | `200` | Engine rates, operation latencies, gauges and server runs over a window (`?window_s=`) |
| `GET` | `/admin/metrics/stores/{ns}/history` | `200` | The same for one store |
| `GET` | `/admin/storage/wal` | `200` | WAL metadata snapshot |
| `GET` | `/admin/storage/vector-index-wal` | `200` | Vector index WAL: segments, tail, retired cut, namespaces holding it |
| `GET` | `/admin/storage/lsm` | `200` | LSM manifest for every namespace |
| `GET` | `/admin/storage/value-log` | `200` | Per-namespace, per-shard value-log utilisation |
| `GET` | `/admin/storage/value-log/{ns}/segments` | `200` | Per-segment garbage breakdown for one namespace |
| `GET` | `/admin/storage/namespaces` | `200` | Namespace registry (doc stores + KV stores) |
| `GET` | `/admin/storage/namespaces/physical` | `200` | Every physical engine namespace, annotated by role |
| `GET` | `/admin/storage/stores/{ns}/kv-meta` | `200` | Engine (LSM+value-log) metrics for one store, doc or KV |
| `GET` | `/admin/storage/system/stores` | `200` | List system-namespace KV and doc stores |
| `GET` | `/admin/storage/system/stores/{ns}/meta` | `200` | Full metadata for one system KV store |
| `GET` | `/admin/storage/index-waste` | `200` | Per-field field-index bitmap/keymap waste + compaction threshold |
| `POST` | `/admin/storage/gc` | `200` | Trigger value-log GC across all namespaces |
| `POST` | `/admin/storage/gc/wal` | `200` | Trigger WAL GC |
| `POST` | `/admin/storage/compact` | `204` | Trigger LSM compaction across all namespaces |
| `POST` | `/admin/storage/index-checkpoint` | `202` | Flush + compact field indexes (and row maps) across all namespaces — runs in background; `409` if one is already running |

---

#### `GET /admin/storage/health`

```bash
curl http://localhost:8080/admin/storage/health
# → {"status":"ok","uptime_s":3601}
```

---

#### `POST /admin/storage/gc`

Trigger value-log GC immediately across all namespaces. Returns per-namespace results.

```bash
curl -X POST http://localhost:8080/admin/storage/gc
```
```json
{
  "namespaces_collected": 3,
  "results": [
    {"namespace": "products", "bytes_reclaimed": 1048576, "bytes_live": 5242880}
  ]
}
```

---

#### `POST /admin/storage/gc/wal`

Run WAL garbage collection now instead of waiting for the next tick. It deletes
the WAL segments wholly below the cut, whose entries are all in SSTables (never
the segment being written), keeping any a field index still needs to replay.

```bash
curl -X POST http://localhost:8080/admin/storage/gc/wal
# → {"bytes_reclaimed": 67108864, "pending_bytes": 1840}
```

`bytes_reclaimed` is the size of the segment files deleted by this pass.
`pending_bytes` is what a restart would replay (from the cut to the tail); the
segments holding those bytes stay until a memtable flush moves the cut past
them. If a WAL GC pass is already running, this one reclaims nothing and
reports `0` for `bytes_reclaimed`.

---

#### `POST /admin/storage/compact`

Trigger LSM compaction across all namespaces.

```bash
curl -X POST http://localhost:8080/admin/storage/compact
# → 204 No Content
```

---

#### `GET /admin/storage/index-waste`

Report the reclaimable dead space in each field index's two append-only stores, alongside the compaction `threshold` (a fraction). The **bitmap** store grows each time a field's buffered changes are written out: each changed bitmap container is appended, with a new directory for its bitmap, and the old copies become dead space. The **keymap** store grows under distinct-value churn. `over_threshold` is `true` when either store has reached the threshold and will be compacted at the next index checkpoint. Use this to decide whether to force a `POST /admin/storage/index-checkpoint`. Fields still building report `null` waste.

This is the fleet-wide view of waste *ratios*; for the absolute on-disk byte *growth* of a single field (logical vs. live bytes) — which a ratio alone hides — use [`GET /admin/indices/{ns}/{field}/blob-stats`](#get-adminindicesnsfieldblob-stats).

```bash
curl http://localhost:8080/admin/storage/index-waste
```
```json
{
  "threshold": 0.5,
  "namespaces": [
    {
      "namespace": "users",
      "ns_id": 1024,
      "fields": [
        {
          "field_id": 1025,
          "field_name": "status",
          "field_type": "Str",
          "bitmap_waste_ratio": 0.12,
          "keymap_waste_ratio": 0.0,
          "over_threshold": false,
          "distinct_count": 5
        }
      ]
    }
  ]
}
```

---

#### `POST /admin/storage/index-checkpoint`

Force an index checkpoint immediately. This runs the **same pass** as the periodic index-checkpoint worker (every 1.75 s by default, `scheduled_tasks.index_checkpoint_interval_ms`) and clean shutdown: it flushes each namespace's dense row map, writes every active field index's buffered changes to disk, and compacts any field-index bitmap store whose waste exceeds `thresholds.index_blob_waste_threshold`. Use it to reclaim field-index dead space on demand rather than waiting for the next tick.

This is the **only** way to trigger field-index compaction on demand — `/admin/storage/compact` is LSM/value-log compaction, a separate subsystem.

Because the flush + compaction can take a long time on a large/wasted index, this **returns `202 Accepted` immediately and runs the pass in the background**; the checkpointed-field count is written to the server log on completion (and any failure is logged there too). If a checkpoint is already running, the request is rejected with `409 Conflict` so passes cannot stack.

```bash
curl -i -X POST http://localhost:8080/admin/storage/index-checkpoint
```
```text
HTTP/1.1 202 Accepted
```
```json
// 409 Conflict when one is already running
{ "error": "an index checkpoint is already running" }
```

---

### Admin Indices API

Index monitoring and bulk operations. Every operation that builds or removes index data is an [index job](#store-states-and-index-jobs): it returns `202 Accepted` with the job's name and runs in the background, and one that conflicts with a running job of the store is refused with `409`.

#### Quick reference

| Method | Path | Response | Purpose |
|--------|------|----------|---------|
| `GET` | `/admin/indices/progress` | `200` | All active index builds across every namespace |
| `GET` | `/admin/indices/vector/queue/summary` | `200` | Global queue depth / lag by namespace |
| `GET` | `/admin/indices/vector/queue/retried` | `200` | All entries with `retry_count > 0` (global) |
| `DELETE` | `/admin/indices/vector/query-cache` | `200` | Clear the cache of query embeddings (all namespaces) |
| `GET` | `/admin/indices/{ns}/health` | `200` | Health of every field index in one namespace: which are missing updates |
| `POST` | `/admin/indices/{ns}/attribute/{field}/repair` | `200` | Repair a field index that is missing updates |
| `GET` | `/admin/indices/vector/corruption-metrics` | `200` | Per-namespace counts of vector entries skipped during search due to corrupt bytes (all namespaces) |
| `GET` | `/admin/indices/{ns}/vector/corruption-metrics` | `200` | Corrupt-skip counts for a single namespace |
| `GET` | `/admin/indices/{ns}/progress` | `200` | Index progress for one namespace |
| `POST` | `/admin/indices/{ns}/attribute/reindex-all` | `202` | Drop + rebuild all field indices |
| `DELETE` | `/admin/indices/{ns}/attribute/drop-all` | `202` | Drop all field indices (no rebuild) |
| `GET` | `/admin/indices/{ns}/rowmap` | `200` | Row IDs held by deleted documents (what `reindex-all` would free) |
| `POST` | `/admin/indices/{ns}/attribute/{field}/reindex/{doc_id}` | `200` | Reindex one document in one field index (doc stores) |
| `GET` | `/admin/indices/{ns}/{field}/blob-stats` | `200` | One field index's on-disk blob growth/waste (`404` if not active) |
| `POST` | `/admin/indices/{ns}/vector/reindex-all` | `202` | Re-enqueue all docs for embedding |
| `POST` | `/admin/indices/{ns}/vector/reindex/{doc_id}` | `200` | Re-enqueue one document for embedding (doc + KV stores) |
| `POST` | `/admin/indices/{ns}/vector/reindex-failed` | `200` | Reset exhausted queue entries |
| `DELETE` | `/admin/indices/{ns}/vector/drop-all` | `202` | Clear all vector index data |
| `GET` | `/admin/indices/{ns}/vector/partition` | `200` | The store's IVF partition at a glance: postings, sizes, maintenance done, last rebuild |
| `GET` | `/admin/indices/{ns}/vector/postings` | `200` | Every posting with its size, state and lineage (cursor-paginated, filterable by state) |
| `GET` | `/admin/indices/{ns}/vector/centres` | `200` | Every IVF centre's metadata and, with `codes=true`, how many chunk codes use it (cursor-paginated) |
| `POST` | `/admin/indices/{ns}/vector/rebuild` | `202` | Re-cluster the store's partition from its stored codes (a `partition_rebuild` job); `409` while another vector job runs |
| `GET` | `/admin/indices/vector/settings` | `200` | The server's semantic-search settings: embedding service, models, TTLs, maintenance and rebuild threads, defaults for new stores |
| `GET` | `/admin/indices/{ns}/vector/recall-check` | `200` | How much of a full read's results the store's searches find among the postings they read: the signal for a rebuild |
| `GET` | `/admin/indices/{ns}/vector/probe-trace` | `200` | One query's walk through the partition: a window of its postings in probe order, with each one's documents and lowest and highest Pass-1 score, against what a normal search returns at a chosen `top_k` |
| `GET` | `/admin/indices/{ns}/vector/history` | `200` | Recorded code-health reads, recall checks and rebuilds, newest first (kept 30 days by default) |
| `GET` | `/admin/indices/{ns}/vector/queue` | `200` | All queue entries for one namespace |
| `GET` | `/admin/indices/{ns}/vector/queue/retried` | `200` | Retried entries for one namespace |
| `GET` | `/admin/indices/{ns}/vector/queue/{doc_id}` | `200` | Look up one queue entry |
| `DELETE` | `/admin/indices/{ns}/vector/queue/{doc_id}` | `204` | Remove one queue entry |
| `POST` | `/admin/indices/{ns}/vector/queue/{doc_id}/retry` | `200` | Reset retry count for one exhausted entry |

---

#### `GET /admin/indices/progress`

All active or recently completed index builds across every namespace, grouped into field (attribute) builds and vector-index progress.

```bash
curl http://localhost:8080/admin/indices/progress
```
```json
{
  "attribute_builds": [
    {
      "kind": "attribute",
      "id": {"kind": "field", "namespace": "users", "field": "country"},
      "status": "running",
      "total": 50000,
      "indexed": 12340,
      "failed": 0,
      "started_at_ms": 1746789000000,
      "updated_at_ms": 1746789010000,
      "completed_at_ms": null,
      "last_error": null
    }
  ],
  "vector_progress": [
    {
      "namespace": "products",
      "indexed_approx": 970,
      "pending": 30,
      "exhausted": 0,
      "progress_pct": 97.0
    }
  ]
}
```

`progress_pct = indexed_approx / (indexed_approx + pending) * 100`. Exhausted entries are excluded from the denominator.

Use `GET /admin/indices/{ns}/progress` for the same view scoped to one namespace.

---

#### `GET /admin/indices/{ns}/health`

Reports every field index in a document store: how far the field-index worker
has applied recent writes, and whether the index is missing updates. A write
queues its field-index changes and returns; a background worker applies them in
memory, and the index is checkpointed to disk every couple of seconds; after a crash it replays the WAL
from its checkpoint. If that replay cannot happen (the WAL it needed was
reclaimed, for example), the index records a **gap**: which keys it may be
missing, or that it needs a full rebuild. Queries that use such a field report
it in `degraded_fields`; this endpoint is the operator's view of the same
condition.

```bash
curl http://localhost:8080/admin/indices/users/health
```
```json
{
  "namespace": "users",
  "degraded": false,
  "degraded_fields": [],
  "fields": [
    {"field_id": 1025, "field_name": "status", "namespace_id": 1024, "active": true, "checkpoint_offset": 396, "gap": null,
     "apply_queue": {"pending": 0, "oldest_pending_ms": 0, "applied_up_to_seq": 5120, "queued": 5000,
                     "applied_by_worker": 4994, "applied_by_writers": 0, "applied_by_barriers": 6, "worker_batches": 2311}},
    {"field_id": 1026, "field_name": "age",    "namespace_id": 1024, "active": true, "checkpoint_offset": 396, "gap": null,
     "apply_queue": {"pending": 2, "oldest_pending_ms": 1, "applied_up_to_seq": 5118, "queued": 5000,
                     "applied_by_worker": 4992, "applied_by_writers": 0, "applied_by_barriers": 6, "worker_batches": 2309}}
  ]
}
```

`checkpoint_offset` is the WAL position the field's on-disk state reflects.
`gap` is `null` for a healthy field; otherwise it describes what is missing and
how it will be repaired.

`apply_queue` (`null` for an inactive field) is the field-index worker's
progress on this field:

| Field | Meaning |
|---|---|
| `pending` | Changes written but not yet applied; queries do not see them yet |
| `oldest_pending_ms` | How long the oldest of them has waited: the field's lag |
| `applied_up_to_seq` | The highest write sequence number whose change is applied |
| `queued` | Changes queued since the field was activated (one per write that changed the field) |
| `applied_by_worker` | Changes the worker applied |
| `applied_by_writers` | Changes writers applied themselves, because the queue passed its cap of 65,536 (the worker had fallen behind) or no worker was running. A growing count means the worker cannot keep up |
| `applied_by_barriers` | Changes applied by the index checkpoint (which applies the queue before recording `checkpoint_offset`) or an explicit `sync_field_indexes` |
| `worker_batches` | Batches the worker applied, at most 1,024 changes each |

Returns `404` if the document store does not exist.

---

#### `POST /admin/indices/{ns}/attribute/{field}/repair`

Repairs a field index that has a gap (see above) and clears it. When the gap
names the affected keys, only those rows are re-indexed; otherwise the field is
rebuilt from every document. Documents are not rewritten, so the repair creates
no WAL traffic and no vector re-embedding. It runs synchronously, so a full
rebuild of a large store takes a while.

```bash
curl -X POST http://localhost:8080/admin/indices/users/attribute/status/repair
```
```json
{"status": "not_degraded", "namespace": "users", "field": "status", "message": "the index has no outstanding gap; nothing to repair"}
```

After a real repair, `status` is `"repaired"` and `result` describes the work
done. Returns `404` if the store does not exist or `{field}` is not one of its
indexed fields.

---

#### `DELETE /admin/indices/vector/query-cache`

Clears the cache of query embeddings. Semantic search caches each query's
embedding for a day (`query_embedding_cache_ttl_secs`), keyed by the embedding
model and the query text and shared by every namespace. Changing
`semantic_search.model` needs no clear, since the new model's entries have
different keys. Clear it when the service starts producing different vectors
under the same model name (another build of the model behind that name);
otherwise repeated queries keep using the old vectors until they expire.

```bash
curl -X DELETE http://localhost:8080/admin/indices/vector/query-cache
# → {"cleared": 0}
```

`cleared` is the number of cached query embeddings removed.

---

#### `GET /admin/indices/vector/corruption-metrics`

Counts of vector-index entries that search **skipped because their bytes failed to deserialize** (corruption or a write-path bug), **broken down per namespace**. In-memory and monotonically increasing since startup (reset on restart) — sample twice to compute a rate, or alert on a non-zero/rising value. Split by pass: `sparse_corrupt_skipped` (Pass 1), `dense_corrupt_skipped` (Pass 2), plus their `total`. A namespace that has never recorded a corruption is omitted; an empty object means none have.

A rising value means stored vectors are corrupt and queries are silently degraded; re-index the affected namespace with [`POST /admin/indices/{ns}/vector/reindex-all`](#post-adminindicesnsvectorreindex-all) to re-embed its documents.

```bash
curl http://localhost:8080/admin/indices/vector/corruption-metrics
```
```json
{
  "products": { "sparse_corrupt_skipped": 2, "dense_corrupt_skipped": 0, "total_corrupt_skipped": 2 }
}
```

---

#### `GET /admin/indices/{ns}/vector/corruption-metrics`

The same corrupt-skip counts for a single namespace `{ns}`. Returns all-zero if the namespace has never recorded a corruption.

```bash
curl http://localhost:8080/admin/indices/products/vector/corruption-metrics
```
```json
{ "sparse_corrupt_skipped": 2, "dense_corrupt_skipped": 0, "total_corrupt_skipped": 2 }
```

---

#### `GET /admin/indices/vector/queue/summary`

Queue depth and lag, grouped by namespace. Each entry is classified as *actionable* (worker will process it), *retrying* (failed at least once, still within retry budget), or *exhausted* (budget spent — needs manual reset or removal).

```bash
curl http://localhost:8080/admin/indices/vector/queue/summary
```
```json
{
  "max_retries_configured": 5,
  "total_pending": 49,
  "total_actionable": 47,
  "total_retrying": 5,
  "total_exhausted": 2,
  "by_namespace": [
    {"namespace": "products", "pending": 30, "actionable": 30, "retrying": 1, "exhausted": 0}
  ]
}
```

---

#### `GET /admin/indices/vector/queue/retried`

All queue entries with `retry_count > 0` across every namespace, paginated.

```bash
curl "http://localhost:8080/admin/indices/vector/queue/retried?page_no=1&page_size=20"
```
```json
{
  "total": 2,
  "page_no": 1,
  "page_size": 20,
  "entries": [
    {
      "namespace": "products",
      "doc_id_hex": "550e8400e29b41d4",
      "doc_id_str": null,
      "retry_count": 3,
      "last_error": "embedding service timeout",
      "text_preview": "ultra-light trail runner with waterproof membrane…"
    }
  ]
}
```

`doc_id_str` is set when the doc-id bytes are printable ASCII; `null` otherwise. `text_preview` is capped at 120 characters.

---

#### `POST /admin/indices/{ns}/attribute/reindex-all`

Drop every field index for `{ns}` and rebuild them all from scratch. Returns `202 Accepted`; progress is visible via `GET /admin/indices/{ns}/progress`.

Between dropping and rebuilding, no index refers to any document, so the store's row map — the dense numbering of documents the indexes use — is reset: the rebuilt indexes number only the documents that exist now, and the IDs of deleted documents are freed (see [`GET /admin/indices/{ns}/rowmap`](#get-adminindicesnsrowmap)). The run is one `reindex_all` job, which cannot be cancelled: it records the indexes it is rebuilding before dropping any, rebuilds them one after the other, and a run interrupted by a crash is finished when the server next starts. A run that failed is taken over by the next one, from its own list. While the indexes rebuild, queries that use them list them in `degraded_fields`.

```bash
curl -X POST http://localhost:8080/admin/indices/users/attribute/reindex-all
# → 202 Accepted  {"namespace":"users","job":"reindex_all","state":"index_maintenance"}
```

Returns `409` while any field job of `{ns}` runs, and `422` when the namespace has no indices to rebuild.

---

#### `GET /admin/indices/{ns}/rowmap`

How much of the store's row map is spent on deleted documents. Every document a field index has seen gets a dense row ID, and the row map never frees one on its own, so after many deletes it holds the IDs of documents that no longer exist. [`reindex-all`](#post-adminindicesnsattributereindex-all) frees them.

```bash
curl http://localhost:8080/admin/indices/users/rowmap
# → {"namespace":"users","uses_row_map":true,"ids_allocated":100000,
#    "live_docs":10000,"dead_ids":90000,"bytes_on_disk":10485800}
```

`uses_row_map` is `false` (with no counts) for a store keyed by `u64` — those take their row IDs from the key — and for a store whose indexes were never built. Counting `live_docs` lists every key, so this is an occasional admin check, not something to poll. Returns `404` for an unknown document store.

---

#### `DELETE /admin/indices/{ns}/attribute/drop-all`

Drop every field index for `{ns}` without rebuilding, and reset the store's row map (no index is left to refer to it). It is a `reindex_all` job that stops after the drops.

```bash
curl -X DELETE http://localhost:8080/admin/indices/users/attribute/drop-all
# → 202 Accepted  {"namespace":"users","job":"reindex_all","state":"index_maintenance"}
```

Returns `409` while any field job of `{ns}` runs, and `422` when the namespace has no indices.

---

#### `POST /admin/indices/{ns}/attribute/{field}/reindex/{doc_id}`

Reindex a **single document's** entry in **one** field index. The field value is re-derived from the document's *current* stored bytes using the same logic as the write path (clear the row's old buckets, re-extract via the field's extractor, insert), so it repairs a single stale or missing index entry without rewriting the document. Only the named field is touched — no other field index is rebuilt and no vector re-embedding is triggered. The operation is O(1) and runs synchronously, returning `200`.

Document stores only — field indices do not exist on KV stores. `{doc_id}` is parsed in the namespace's key format (the same format as `GET /stores/{ns}/docs/{id}`).

```bash
curl -X POST http://localhost:8080/admin/indices/users/attribute/status/reindex/42
```
```json
{ "status": "reindexed", "namespace": "users", "field": "status", "doc_id": "42" }
```

Returns `404` when the namespace is unknown, `{field}` is not an indexed field of it, or no document with `{doc_id}` exists. Returns `409` when the field index is registered but not yet active (still building). Returns `400` when `{doc_id}` is not valid for the namespace's key type.

---

#### `GET /admin/indices/{ns}/{field}/blob-stats`

On-disk blob growth for a **single** field index. Each field keeps two append-only stores — the **bitmap** store (each distinct value's bitmap stored as one blob per container plus a directory listing them; the changed containers and a new directory are appended each time the field's buffered changes are written out: at every index checkpoint, or sooner when the write buffers reach `thresholds.index_overlay_hard_bytes`) and the **keymap** store (slot → value) — and this reports, per store, the **logical** bytes (everything ever appended = live + stale) versus the **live** bytes (what survives compaction), their waste ratios, and the field's `distinct_values` count. `over_threshold` is `true` when either store has reached the compaction `waste_threshold`.

Unlike [`GET /admin/storage/index-waste`](#get-adminstorageindex-waste), which reports only waste *ratios* across all fields, this surfaces the absolute blob *growth* between compactions that a ratio hides — the failure mode of a field whose bitmaps change on every spill (e.g. a boolean over many documents under steady writes), whose bitmap blob can grow to many times its live footprint between compactions. A large, high-waste `bitmap_logical_bytes` is the signal to force a [`POST /admin/storage/index-checkpoint`](#post-adminstorageindex-checkpoint). The same condition is logged as a checkpoint warning when a field's bitmap blob exceeds 64 MiB logical with ≥50% waste.

```bash
curl http://localhost:8080/admin/indices/users/status/blob-stats
```
```json
{
  "namespace": "users",
  "field": "status",
  "waste_threshold": 0.5,
  "over_threshold": true,
  "distinct_values": 2,
  "bitmap_logical_bytes": 104857600,
  "bitmap_live_bytes": 8192,
  "bitmap_waste_ratio": 0.99,
  "keymap_logical_bytes": 256,
  "keymap_live_bytes": 256,
  "keymap_waste_ratio": 0.0
}
```

Returns `404` when `{field}` has no active index in `{ns}` (unknown field, or still building).

---

#### `POST /admin/indices/{ns}/vector/reindex-all`

Re-enqueue every document in `{ns}` for embedding (equivalent to a fresh full index build), as a `vector_reindex` job. The store is read 1,000 documents at a time, and the job saves how far it got after each page, so a restart resumes it; so memory stays bounded on any store size; the vector entry of `GET /stores/{ns}/indices` shows the count enqueued so far (`total`). Writes may continue meanwhile: the worker checks every entry against its document before embedding, so a document changed during the reindex is embedded with its current text.

```bash
curl -X POST http://localhost:8080/admin/indices/products/vector/reindex-all
# → 202 Accepted  {"namespace":"products","job":"vector_reindex","state":"index_maintenance"}
```

A cancel stops it at its next page; what it has queued is embedded as usual. Returns `409` while another vector job of the store runs, and `422` when semantic search is not enabled.

---

#### `POST /admin/indices/{ns}/vector/reindex/{doc_id}`

Re-enqueue a **single** document for vector (re-)embedding — the same enqueue the write path and `vector/reindex-all` use, scoped to one document. The async worker embeds and indexes it on its next pass, so this returns `200` immediately (not `202`: the enqueue itself is synchronous and durable, only the embedding is deferred).

Works for both document stores and semantic-search KV stores (the namespace kind is detected automatically); for a KV store `{doc_id}` is the key string, otherwise it is parsed in the namespace's key format. The JSON `status` is:

- `enqueued` — the document was queued for embedding.
- `not_found` — no document with that id exists.
- `skipped_empty_text` — the document produced no embedding text, so nothing was queued.

```bash
curl -X POST http://localhost:8080/admin/indices/products/vector/reindex/sku-123
```
```json
{ "status": "enqueued", "namespace": "products", "doc_id": "sku-123" }
```

Returns `422` when the namespace is not semantic-search-enabled, `404` when it does not exist, and `400` when `{doc_id}` is not valid for the namespace's key type.

---

#### `POST /admin/indices/{ns}/vector/reindex-failed`

Reset `retry_count` to zero for every exhausted queue entry in `{ns}`, making them actionable again. Returns `200` with `{ "retried": N }`.

```bash
curl -X POST http://localhost:8080/admin/indices/products/vector/reindex-failed
# → {"retried": 3}
```

---

#### `DELETE /admin/indices/{ns}/vector/drop-all`

Turn semantic search off and clear all vector index data: queue entries, the `{ns}_sparse_vector`, `{ns}_dense_vector`, and `{ns}_sparse_vector_meta` companion namespaces, and the partition. Semantic search is off before the reply; the removal is a `vector_cleanup` job, the same as [`DELETE /stores/{ns}/indices/vector`](#delete-storesnsindicesvector).

```bash
curl -X DELETE http://localhost:8080/admin/indices/products/vector/drop-all
# → 202 Accepted  {"namespace":"products","job":"vector_cleanup","state":"index_maintenance"}
```

Works for both document stores and semantic-search KV stores. A document store can turn semantic search back on by amending its schema; a KV store chooses it when it is created, so turning it back on means re-creating the store.

Returns `409` while another vector job of the store runs, and `422` when semantic search is not enabled.

---

#### `GET /admin/indices/{ns}/vector/partition`

The store's IVF partition at a glance, from memory: `postings` (K), `entries`,
`chunks`, `size_p10_p50_p90_max` (chunks per posting), `splits`,
`unfinished_operations` (maintenance a crash interrupted, finished at startup),
`maintenance` (splits, merges, reassignments and chunk moves since the partition
loaded), the store's `target_posting_size`, `split_limit` and `merge_limit`, and
`rebuild` (the last rebuild since the server started, or `null`), and
`size_histogram`: the postings that are not retired, by size, as `counts` in 24
bins of `bin_width` chunks from 0, wide enough to show the split limit. With
`?codes=true` it also reads every chunk code (a *code-metrics pass*) and adds
`codes` (mean centre drift and error band), `reencode_candidates` and
`codes_computed_at_ms`, and records them in the
[history](#get-adminindicesnsvectorhistory). The server keeps the store's last
pass: code-sorted pages of the posting and centre lists are served from it. `last_recall_check` is the latest
recorded [recall check](#get-adminindicesnsvectorrecall-check), or `null`; it is
read from the history, never run here.

Centre drift says how far codes have moved from the centre they were encoded
against. It is a reason to re-encode (re-embed with `vector/reindex-all`), not
to rebuild: a rebuild re-encodes nothing and moves every code, so it raises
drift.

```bash
curl http://localhost:8080/admin/indices/products/vector/partition
```

---

#### `GET /admin/indices/{ns}/vector/postings`

Every posting, retired ones included, with its size, state (`active`,
`draining`, `retired`), centre, parent and origin (`root`, `split`, `rebuild`,
or `seed` for a store created before partitions grew by themselves).
Cursor-paginated: `cursor`, `limit` (default 1,000, at most 10,000); sorted by
`sort` (`id`, `entries`, `chunks`, `drift`) and `order` (`asc`, `desc`).
`state` (`active`, `draining`, `retired`) lists only postings in that state, and
`matched` is how many there are. A retired posting holds no chunks; it is kept
as a small record (its id, centre, parent and origin) so the split tree stays
complete and its id is never handed out again.

Without code metrics everything comes from memory. With `codes=true` each
posting also has `codes` (its centre drift, error band and foreign and
zero-centre shares), and `codes_computed_at_ms` says when they were computed:

- Sorted by `id`, `entries` or `chunks`, only the page's postings' codes are
  read, afresh, for every page.
- Sorted by `drift`, which needs every posting's, they come from the store's
  last code-metrics pass (`partition?codes=true`), or a pass is run once if
  there is none. Postings created since that pass have no `codes` and sort
  last; run `partition?codes=true` again to refresh. Paging reads nothing more.

Nothing here is recorded in the history: only a code-metrics pass is.

```bash
curl 'http://localhost:8080/admin/indices/products/vector/postings?state=active&sort=chunks'
```

---

#### `GET /admin/indices/{ns}/vector/centres`

Every centre of the store's partition, without its vector: the postings that
name it as theirs, the most live of their states (`active`, `draining`,
`retired`, or `none` when no posting names it), how that posting was created,
and the centre's norm. A centre is what a chunk code is encoded against, and a
code keeps its centre when a split or rebuild moves it to another posting, so a
retired posting's centre usually stays in use.

With `codes=true` each centre also has `codes` (chunk codes encoded against it)
and `code_postings` (the postings those codes are filed under), and `unused`
counts the centres that no posting that is not retired names and no code uses —
the ones that could be reclaimed. These come from the store's last
code-metrics pass (`partition?codes=true`), or a pass is run once if there is
none (it reads every chunk code: about half a second for 170,000 chunks), and
`codes_computed_at_ms` says when it ran. Paging reads nothing more. Without
`codes`, everything comes from memory.

Cursor-paginated like the posting list; sorted by `sort` (`id`, `codes`, which
implies `codes=true`, or `postings`) and `order`, filtered by `state`.
`by_state` counts every centre.

```bash
curl 'http://localhost:8080/admin/indices/products/vector/centres?codes=true&state=retired&sort=codes&order=asc'
# → {"centres": 1893, "by_state": {"active": 946, "retired": 947}, "unused": 23,
#    "matched": 947, "results": [{"centre_id": 37, "state": "retired", "postings": [37],
#    "created_by": "split", "norm": 0.633, "codes": 0, "code_postings": 0}, ...], "next_cursor": null,
#    "codes_computed_at_ms": 1764300000000}
```

---

#### `POST /admin/indices/{ns}/vector/rebuild`

Re-cluster the store's partition from its stored chunk codes: k-means over every
chunk, then each chunk moves to its nearest new posting, and the usual splits
and merges follow. No embedding request is made and no code is re-encoded.
Searches and writes continue throughout. It is a `partition_rebuild` job: a
cancel stops it until its plan is recorded (after k-means), never after, and a
rebuild cut short by a crash is not run again: the partition's journal finishes
it if it got past its publish, or abandons it, and the job is recorded
complete or failed to match. Centres chosen one split at a time are a worse map than one fit on
everything stored now, which costs recall when a search reads a small share of
the store (measured: up to 4.4 points of recall@10 at a 1% read, up to 1.3 at
5%, nothing at the default `max_probes` on stores of 5k and 57k documents). Run the
[recall check](#get-adminindicesnsvectorrecall-check) to see whether it applies,
and again afterwards. It also moves a store created before partitions grew by
themselves onto its own centres.

The optional body sets how many postings to fit; by default as many as are
active now, so a search probes about as many as before. K-means runs on its own
threads (`[semantic_search.maintenance] rebuild_threads`, 1 or 2), never those
searches use.

```bash
curl -X POST http://localhost:8080/admin/indices/products/vector/rebuild
# → 202 {"namespace": "products", "job": "partition_rebuild", "state": "index_maintenance",
#        "rebuild": {"state": "running", ...}}
curl -X POST http://localhost:8080/admin/indices/products/vector/rebuild \
  -H 'Content-Type: application/json' -d '{"postings": 500}'
```

Progress and the result are the `rebuild` field of
[`GET /admin/indices/{ns}/vector/partition`](#get-adminindicesnsvectorpartition):
`state` (`running`, `done`, `failed`, `cancelled`), `started_at_ms`, `finished_at_ms`, and
`report` (`postings_before`, `postings_fitted`, `postings_after`, `chunks`,
`iterations`, `chunks_moved`) or `error`. The finished status is also recorded in
the [history](#get-adminindicesnsvectorhistory). Returns `409` while another
vector job of the store runs, `400` for `postings` of 0, and `422` when semantic search is not
enabled.

---

#### `GET /admin/indices/{ns}/vector/recall-check`

Answers "would a rebuild help this store?" by measuring what a rebuild can
change: how much of a full read's results a search finds among the `max_probes`
postings it reads.

It samples real queries from the query-embedding cache: the embeddings of recent
searches with the store's model and dimension. With fewer than 20 cached, it
samples stored chunks instead and uses each one's reconstruction as a query
(leaving that chunk's own document out of the results). Either way it makes no
embedding request; `query_source` (`cached_queries` or `stored_chunks`) says
which it used. Chunk queries are a weaker signal: on one store they did not
move after a rebuild that gained 3 points of recall@10. Each query is
searched twice: with the store's settings, and with every posting read.
**Overlap@k** is the share of the full read's top k that the normal search also
found. On a store of more than 500,000 entries the second search
reads the nearest postings up to 500,000 entries instead of every posting, which
bounds its memory (a search holds what it scans until it returns);
`reference_is_full_read` says which.

| Parameter | Default | Meaning |
|---|---|---|
| `sample` | 100 | Queries, 1 to 1,000 |
| `seed` | fixed | Same seed, same queries: use it to compare before and after a rebuild |
| `min_overlap` | 0.95 | Overlap@10 below which the verdict is `below_target` |
| `min_probes`, `max_probes` | the store's | Check reading another number of postings, validated as for a search |

The response holds `verdict`, `seed`, `query_source`, `sampled`, `entries`, `postings`,
`min_probes`, `max_probes`, `read_share` (mean share of entries a search read),
`probes_mean`, `reference_is_full_read`, `reference_share`, `overlap` (`k` and
`mean` at 10, 20, 30, 40, 50 and 100),
`overlap_at_10_p10`, `search_ms`, `full_read_ms` and `elapsed_ms`. The verdict:

| `verdict` | Meaning | Do |
|---|---|---|
| `read_in_full` | Every search already reads every posting | Nothing: no partition can change the results |
| `ok` | Overlap@10 ≥ `min_overlap` | Nothing |
| `below_target` | Searches miss part of what a full read finds | Rebuild, wait for it, check again with the same `seed`. Keep the rebuild if overlap rose; if it did not, raise `max_probes` instead |
| `empty` | No chunks stored | — |

Read the overlap against the same check before and after a change, not against
a fixed bar: its level depends on the data. On stores grown from one posting,
real-query overlap@10 at a 1% read share was 0.56–0.63 (5,000 documents) and
0.85–0.91 (57,000 documents); a rebuild raised it 2–5 points there, matching the
recall@10 it gained, up to 3 at 5%, and nothing at 20% or at the default
`max_probes`.

**Cost.** One search and one full read per query, one query at a time; each
takes the same scoring slot as a client search, so a check adds about one
client's load while it runs. Measured with 300 queries: 1.2–2.1 s on a store of
23,000 chunks (full read 3–4 ms), 7.5–12.7 s on one of 173,000 chunks (full read
21–24 ms). The full read costs in proportion to the entries read, up to the
500,000-entry cap (about 0.1 s and 150 MB per query), so on a large store use a
smaller `sample`, off-peak. Nothing runs unless asked.

```bash
curl 'http://localhost:8080/admin/indices/products/vector/recall-check?sample=200'
```

Each result is recorded in the [history](#get-adminindicesnsvectorhistory).
Returns `400` for a parameter out of range or an unknown one, `404` for an
unknown store and `422` when semantic search is not enabled.

---

#### `GET /admin/indices/{ns}/vector/probe-trace`

Shows how one query walks the store's partition. A search's first pass
(**Pass 1**) reads only the postings (clusters of chunk codes) nearest the
query: `max_probes` of them. This ranks every posting by distance from the
query, takes a window of that order, and scores every document in the window
exactly as Pass 1 does: by its best chunk's estimated dot product with the
query. The window can sit anywhere, past `max_probes` too, so you can look at
what a search leaves unread. The web console draws it under *Vector Indexes → Probe
trace*.

To say whether a posting matters, the response also runs the store's own search
for the query (its `baseline`) and marks each reported document as returned by
it or not. A document whose Pass-2 score is above the search's last result but
which the search does not return was missed: Pass 1 never made it a candidate.
A document can score above that line and still be returned, through a chunk in
a nearer posting. `top_k` sets how deep that search goes, up to 10,000
results, without changing the store's settings: the deeper it goes, the lower
its last result scores.

| Parameter | Default | Meaning |
|---|---|---|
| `query` | required | The query text, embedded as a search embeds it (from the query-embedding cache when it is there) |
| `start` | 0 | First probe rank in the window; 0 is the posting nearest the query |
| `end` | `start` + the store's `max_probes` without `start`, `start` + 1,024 with it; at most the store's postings | One past the last probe rank in the window |
| `top_k` | the store's `top_k` | Results the baseline search returns, 1 to 10,000. Pass 2 only re-ranks what Pass 1 hands it, so the baseline's Pass 1 keeps the store's `first_pass_top_k` candidates, or `top_k` when that is more |

The window must satisfy `start < end <=` the store's postings and hold at most
1,024 postings, what the web console's graph shows usefully. Ranking is cheap; only
the window is read, so a window far down the order costs no more than one near
the query.

The response holds `namespace`, `query`, `start`, `end`, `active_postings`
(postings the store has), `pass1_bits`, `baseline` and `postings`, nearest
first. `baseline` is the store's own search of the query:

| Field | Meaning |
|---|---|
| `n_probes` | Postings it probed: the store's `max_probes` (all of a store with fewer), or more when its adaptive probe read on |
| `top_k`, `results` | Results it returns at most, and returned |
| `first_pass_top_k` | Candidates its Pass 1 handed to Pass 2 |
| `lowest_pass2` | The Pass-2 score of its last result: what a document must beat to be returned; `null` with no results |

Each posting has:

| Field | Meaning |
|---|---|
| `rank` | Probe rank, counted from the nearest posting whatever the window |
| `posting_id`, `centre_id` | The posting, and the centre its new codes are encoded against |
| `distance` | Euclidean distance from the query to the posting's routing centroid: what probing ranks by |
| `documents` | Documents with chunks in the posting, each scored once |
| `max`, `min` | The highest and lowest document score in the posting, each as `{dot_product, pass2, in_results, id}`; `null` for an empty posting. `pass2` is that document's Pass-2 score, what search results are ranked by: its whole-document code against the query, averaged with its best chunk's score when the store's `chunk_weight` is above 0. `in_results` says whether the baseline search returns it |

Two postings just past where the search stops, in a 611-posting store that
searches 256, compared against a search for 1,000 results:

```bash
curl 'http://localhost:8080/admin/indices/fiqa_trace/vector/probe-trace?query=how%20do%20index%20funds%20compare%20to%20bonds&start=260&end=262&top_k=1000'
```

```json
{
  "namespace": "fiqa_trace", "query": "how do index funds compare to bonds",
  "start": 260, "end": 262, "active_postings": 611, "pass1_bits": 1,
  "baseline": {"n_probes": 256, "top_k": 1000, "first_pass_top_k": 1000, "results": 1000, "lowest_pass2": 0.05},
  "postings": [
    {"rank": 260, "posting_id": 328, "centre_id": 328, "distance": 1.136, "documents": 5,
     "max": {"dot_product": 0.215, "pass2": 0.218, "in_results": false, "id": 13656},
     "min": {"dot_product": 0.067, "pass2": 0.139, "in_results": true, "id": 14731}},
    {"rank": 261, "posting_id": 726, "centre_id": 726, "distance": 1.136, "documents": 33,
     "max": {"dot_product": 0.275, "pass2": 0.275, "in_results": true, "id": 30044},
     "min": {"dot_product": 0.031, "pass2": 0.037, "in_results": false, "id": 10006}}
  ]
}
```

Document 13656 scores 0.218 in Pass 2, above the last result's 0.05, but the
search does not return it: it was missed, because the search never reads this
posting. Document 30044 scores higher and is returned already: another of its
chunks lies in a posting the search reads. Without `top_k` the same window is
compared against the store's 100 results, whose last scores 0.327, so neither
posting holds a missed document.

**Cost.** One embedding request (none when the query is cached), one search
(its Pass 2 reads one whole-document code per Pass-1 candidate, so a large
`top_k` costs more), then one Pass 1 over the window and a Pass-2 score for at
most two documents per posting. It takes the same scoring slot as a client search, and it holds what it
scans until it returns. Two requests rank the postings separately, so if the
partition splits or merges between them, their windows may not line up
exactly. Returns `400` for a missing or blank `query`, a window that is empty,
past the store's postings or wider than 1,024, a `top_k` outside 1 to 10,000,
or an unknown parameter; `404`
for an unknown store; `422` when semantic search is not enabled.

---

#### `GET /admin/indices/vector/settings`

The server's `[semantic_search]` settings as it runs with them:
`embedding_service_url`, `supported_models` (empty: any model the service
serves), the request and connect timeouts, `query_embedding_cache_ttl_secs`,
`partition_history_ttl_secs`, `maintenance_threads`, `rebuild_threads` (at most
`max_rebuild_threads`), the recall check's limits (`max_sample`,
`min_cached_queries`, `max_reference_entries`, `default_min_overlap`), and
`namespace_defaults`: the search and maintenance settings a store is given when
it enables semantic search. A store's own settings are in its schema
(`vector_index`). Returns `422` when semantic search is not configured.

```bash
curl http://localhost:8080/admin/indices/vector/settings
```

---

#### `GET /admin/indices/{ns}/vector/history`

What the store's partition looked like over time, without recomputing anything:
every code-metrics pass (`kind` `codes`: a `partition?codes=true` read, or the
pass a code-sorted posting or centre page ran when there was none), recall check
(`recall_check`) and finished rebuild (`rebuild`), each with `recorded_at_ms` and
the result as its endpoint returned it under `data`. Newest first; `kind` keeps
one kind, `limit` sets how many (default 50, at most 1,000). Records are kept in
the system TTL store `system_partition_history` for
`[semantic_search] partition_history_ttl_secs` (default 30 days; the response's
`ttl_secs`), and written only when one of those operations runs.

```bash
curl 'http://localhost:8080/admin/indices/products/vector/history?kind=recall_check&limit=10'
```

Returns `400` for an unknown `kind` or a `limit` out of range, `404` for an
unknown store and `422` when semantic search is not enabled.

---

#### `GET /admin/indices/{ns}/vector/queue`

All pending queue entries for one namespace, paginated.

```bash
curl "http://localhost:8080/admin/indices/products/vector/queue?page_no=1&page_size=20"
```

Returns the same `{total, page_no, page_size, entries}` shape as `/admin/indices/vector/queue/retried`.

---

#### `GET /admin/indices/{ns}/vector/queue/{doc_id_hex}`

Look up one queue entry by its hex-encoded doc-id.

```bash
curl http://localhost:8080/admin/indices/products/vector/queue/550e8400e29b41d4
```

Returns `400` for invalid hex. Returns `404` if not found.

---

#### `DELETE /admin/indices/{ns}/vector/queue/{doc_id_hex}`

Remove one queue entry manually. Use for entries that are exhausted and should not be retried.

```bash
curl -X DELETE \
  http://localhost:8080/admin/indices/products/vector/queue/550e8400e29b41d4
# → 204 No Content
```

Returns `400` for invalid hex. Returns `404` if not found.

---

#### `POST /admin/indices/{ns}/vector/queue/{doc_id_hex}/retry`

Reset the retry count for one exhausted entry, making it actionable again.

```bash
curl -X POST \
  http://localhost:8080/admin/indices/products/vector/queue/550e8400e29b41d4/retry
```

Returns `422` if the entry has not yet exhausted its retry budget.

---

## Predicate syntax

Predicates reference indexed field names. An index field name is an identifier — a letter or `_` followed by letters, digits or `_` — and cannot be a keyword (`AND`, `OR`, `NOT`, `IN`, `TRUE`, `FALSE`, in any case); creating an index on any other name is rejected with `400`. Indexed fields are top-level document keys. Operators and examples:

| Operator   | Example                          | Applicable types   |
|-----------|----------------------------------|--------------------|
| `=`        | `status = "active"`              | str, int, bool     |
| `!=`       | `status != "deleted"`            | str, int, bool     |
| `<`        | `age < 18`                       | int                |
| `<=`       | `age <= 65`                      | int                |
| `>`        | `amount_usd > 100`               | int                |
| `>=`       | `age >= 18`                      | int                |
| `AND`      | `status = "active" AND age >= 18` | —                 |
| `OR`       | `status = "active" OR status = "trial"` | —          |
| `IN`       | `status IN ("active", "trial")`  | str, int, bool     |
| `NOT`      | `NOT status = "deleted"`         | —                  |
| `IS MISSING` | `status IS MISSING`            | any indexed field  |
| `CONTAINS` | `skills CONTAINS "rust"`         | list fields        |
| `CONTAINS ANY` | `skills CONTAINS ANY ("rust", "go")` | list fields |
| `CONTAINS ALL` | `skills CONTAINS ALL ("rust", "go")` | list fields |

String values must be quoted with `"`. Boolean values are `true` or `false` (unquoted).

A list field takes only the `CONTAINS` operators and `IS MISSING`; `=`, `!=`, `IN`
and the comparisons on one return `400`, as does `CONTAINS` on a single-value field.

`IS MISSING` matches the documents in which the field is absent or `null`. An empty
array is not missing: it says there are no values. `NOT` considers only documents
that have a value for the field, so `NOT skills CONTAINS "rust"` finds documents
with an empty `skills` but not those without one. Add `OR skills IS MISSING` to
include them.

**Examples:**

```
# Single condition
status = "active"

# Compound condition
status = "active" AND age >= 18 AND verified = true

# OR condition
country = "US" OR country = "CA"

# Negation
NOT status = "deleted"

# Knows Rust, and does not say where they live
skills CONTAINS "rust" AND country IS MISSING
```

---

## Error responses

All errors return JSON with an `"error"` key:

```json
{"error": "doc store 'orders' not found"}
```

| HTTP status | When                                                     |
|-------------|----------------------------------------------------------|
| `400`       | Invalid ID / key format, bad schema, type mismatch, malformed request |
| `404`       | Namespace, document, or KV key not found                 |
| `409`       | Store already exists; field already indexed; the store is being created or dropped; it has index jobs running (no drop); an index job conflicts with a running one; the job cannot be cancelled |
| `422`       | Semantic search requested but not enabled, or its model not allowed or not served; no indices to rebuild; entry not yet exhausted |
| `500`       | Internal database error                                  |
| `503`       | The lifecycle governor has stopped (it failed too often): no store can be created or dropped and no index job started until the server restarts; the embedding service is unavailable |

---

## Bulk loading data

Use the `bulk_load` tool from the `minnal_tools` crate to bulk-load a [JSONL](https://jsonlines.org/) file (one JSON object per line) into a store. The loader streams each line to the running server over the REST API, so **the server must already be up**. By default the namespace must already exist; pass `--schema <schema.json>` to import the schema first.

### Build

```bash
cargo build --release -p minnal_tools
# binary: target/release/minnal_tools
```

### Usage

```
# Document store
minnal_tools bulk_load [--no-wal] [--schema <schema.json>] <url> <namespace> <id_field> <data.jsonl>

# KV store
minnal_tools bulk_load --kv [--no-wal] [--schema <schema.json>] <url> <namespace> <key_field> <value_field> <data.jsonl>
```

| Argument     | Description                                                  |
|-------------|--------------------------------------------------------------|
| `url`        | Base URL of the running doc store REST API (e.g. `http://localhost:8080`) |
| `namespace`  | Name of the target doc store                                |
| `id_field`   | JSON field name whose value becomes the document ID          |
| `key_field`, `value_field` | (`--kv`) JSON field names holding each row's key and value |
| `data.jsonl` | Path to the JSONL file                                       |

| Flag                | Description                                                  |
|---------------------|-------------------------------------------------------------|
| `--kv`              | Load a KV store instead of a document store. |
| `--schema <file>`   | Import the schema (`POST /admin/stores/import`) before loading. An existing store is reused, so re-runs are safe. The schema's `namespace` must match the `namespace` argument, and its `store_type` must match the store kind (`--kv` for `"kv"`). Without this flag the namespace must already exist. |
| `--no-wal`          | Append `?skip_wal=true` to each write for maximum throughput. Data written this way is **unrecoverable on a crash** — only use when re-running the load is acceptable (e.g. an initial import from a source of truth). |

The tool first calls `GET /stores` to confirm the namespace exists and resolve its `key_type` (after importing the schema if `--schema` was given), then `PUT`s each document. The `id_field` value is parsed according to the store's `key_type` — UUID string for `uuid`, integer (number or numeric string) for `u64`/`u128`, JSON string of 1–50 UTF-8 bytes for `str`. String keys are percent-encoded into the request URL, so they may contain spaces and other reserved characters. The id field is **not** removed from the stored document.

### Example

Given `users.jsonl`:

```jsonl
{"id": "550e8400-e29b-41d4-a716-446655440001", "name": "Alice", "status": "active", "age": 30}
{"id": "550e8400-e29b-41d4-a716-446655440002", "name": "Bob",   "status": "inactive", "age": 25}
```

Load (with the server running at `http://localhost:8080`):

```bash
./target/release/minnal_tools bulk_load http://localhost:8080 users id users.jsonl
```

Output:

```
namespace 'users' found  key_type=Uuid
id_field='id'
done  loaded=2 documents  skipped=0  total=2  elapsed=0.05s
```

Lines with a missing or unparseable `id_field`, invalid JSON, or a rejected `PUT` are skipped with a warning and counted in `skipped`; valid lines continue to be processed. When there are any failures, the offending lines and their reasons are written to a sibling `<data>.errors` file.

---

## On-disk layout

```
{db_path}/
  wal/                        ← the main write-ahead log: {segment_id}.log segments (64 MiB), metadata
  vector_index_wal/           ← the vector index WAL: {segment_id}.log segments, retired_cut
  fail_logs/                  ← written only if WAL recovery could not apply an entry
  ns_system_catalog/          ← every namespace's id and TTL settings, every field index's id and type, the id counter
  ns_{namespace}/             ← one directory per namespace (doc store, KV store, or vector companion)
    lsm/                      ← keys: level0/, level1/level1_{bucket}.dat
    value_logs/               ← values: value_log_{bucket}.seg{id}, value_log_{bucket}.metadata
  ns_{namespace}_sparse_vector/      ← chunk embeddings (1, 2 or 4 bits), keyed by [posting_id ‖ doc_id] (Pass 1)
  ns_{namespace}_dense_vector/       ← multi-bit whole-document embeddings, keyed by doc_id (Pass 2)
  ns_{namespace}_sparse_vector_meta/ ← each document's postings and chunk counts, used to clean up on update and delete
  ns_{namespace}_ivf_centres/        ← the store's IVF centres
  ns_{namespace}_ivf_postings/       ← its postings: routing centre, state, parent
  ns_{namespace}_ivf_journal/        ← partition maintenance in progress, finished after a crash
  ns_system_pending_vec_index/       ← queue of documents waiting to be embedded
  ns_system_qemb_cache/              ← cached query embeddings
  ns_system_schema/                  ← every store's schema, keyed by store name
  ns_system_namespace_maintenance/   ← every index job's record and progress (builds, reindex-all, vector jobs)
  ns_system_lifecycle_audit/         ← the lifecycle audit log (TTL: `[lifecycle] audit_retention_days`)
  ns_system_partition_history/       ← partition health reads, recall checks and rebuilds (TTL)
  field-index/
    {ns_id}/                  ← the namespace's id (a number); doc stores only, KV stores have no field indices
      {field_id}/
        blobs.keys, blobs.vals ← one RoaringBitmap per field value (append-only blob store)
        keymap                ← field value → bitmap slot
        checkpoint            ← WAL position the field's on-disk state reflects
        gap.json              ← present only when the field is missing updates
      rowmap/                 ← document key ↔ dense row id, shared by the namespace's fields
```

Schemas are stored in `system_schema` as JSON, one entry per store, written
through the write-ahead log (durable when the call returns); the server serves
them from an in-memory copy that each schema change updates. A store's schema
record also holds its [state](#store-states-and-index-jobs): it is written first
when the store is created (`creating`, which reserves the name) and removed last
when it is dropped. Every schema
declares a mandatory `store_type` field — `"doc"` or `"kv"` — which tells the
two kinds apart. Both kinds share the namespace names, so a doc store and a KV
store cannot have the same name, and no store may be named `system` or start
with `system_`. Creating a store answers `409` if a namespace of that name already
holds keys written directly through the library. A store's name also cannot end in `_sparse_vector`,
`_sparse_vector_meta`, `_dense_vector`, `_ivf_centres`, `_ivf_postings` or
`_ivf_journal`: those namespaces hold the vector index of the store named by the
rest.
