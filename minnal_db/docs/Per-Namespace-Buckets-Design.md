# Per-namespace bucket counts

## The problem

Every namespace in a minnal database is split into **buckets**. A key's bucket
is chosen by hashing the key's first 8 bytes, and each bucket has its own LSM
level-1 file and its own value log. Buckets exist for parallelism: writes to
different buckets do not wait on each other's value-log lock, compaction merges
each bucket separately, and batch reads and scans read the buckets on parallel
threads.

Each bucket holds two files open for as long as its namespace is open: the L1
file and the value log's active segment. Once a namespace has data, a bucket
can also keep up to 32 older value-log segments open for reading. So a
namespace with the default 8 buckets holds at least 16 files open from the
moment it is opened, even when it is empty.

That adds up quickly, because the engine and the document store run many
namespaces of their own: a fresh API server has eight, and every semantic store
has seven. With 8 buckets each, a fresh server held 142 descriptors and its
first semantic store took it to 285, past the default per-process limit of 256
on macOS. The engine raises that limit when it opens
(`support/open_file_limit.rs`), but most of those descriptors belonged to
namespaces that hold a few kilobytes.

## Which namespaces need many buckets

Buckets pay off only for a namespace with many concurrent writes, large merges
or large batch reads. Most of the engine's own namespaces have none of these:

| Namespace | What it holds | Write rate | Buckets |
|---|---|---|---|
| `system_catalog` | one record per namespace and field | a few per store create or drop | 1 |
| `system` | engine-internal shared data | low | 1 |
| `system_schema` | one record per store | a few per schema change | 1 |
| `system_namespace_maintenance` | one record per index job | a few per job | 1 |
| `system_lifecycle_audit` | one record per lifecycle event (TTL) | a few per event | 1 |
| `system_metrics` | one sample per scope per interval (TTL) | one batch per interval, from one task | 1 |
| `system_partition_history` | recall checks and rebuilds (TTL) | rare | 1 |
| `{ns}_ivf_centres`, `{ns}_ivf_postings`, `{ns}_ivf_journal` | a store's vector partition | partition maintenance only, under its own lock | 1 |
| `system_pending_vec_index` | the embed queue: every queued document's text | every document write | default |
| `system_qemb_cache` | query embeddings (TTL) | every search that misses | default |
| `default`, the stores, `_sparse_vector`, `_sparse_vector_meta`, `_dense_vector` | users' data and the vector index | every write; large scans | default |

The partition namespaces are read when a partition loads and when maintenance
runs, never by a search. The embed queue and the query cache keep the default
because every document write and every missed search writes to them, and one
bucket would put all of those writes behind one value-log lock.

## How it works

### A bucket count per namespace

A namespace's bucket count is chosen **when it is created** and never changes
afterwards, because a key's bucket depends on the count: opening a namespace
with a different count would look every key up in the wrong bucket and find
nothing, silently.

The count is kept in the system catalog, in the namespace's record
(`ns/{name}`), beside its id and TTL settings. Every store is opened by one
function, `Database::open_store_files`, with the count its record holds. The
catalog itself is the exception, since it is opened before any record can be
read: its count is compiled in (`CATALOG_BUCKETS`, 1).

### Choosing the count

A namespace is created through `AsyncDb::namespace_with(name, options)`, where
`NamespaceOptions` carries the bucket count and an optional TTL:

- `NamespaceOptions::default()` creates the namespace with the database's
  default count, `[sharding] num_buckets`. `AsyncDb::namespace` and
  `AsyncDb::namespace_with_ttl` use it.
- `NamespaceOptions::small()` creates it with one bucket.

The namespaces that get one bucket are all named by the engine or the document
store, never by users, so the choice is made where each is created:
`SchemaStore::open`, `MaintenanceStore::open`, `AuditLog::open`, the doc store's
open for `system_metrics`, `history_namespace` for the partition history, and
`create_vector_namespaces` for the three partition namespaces. The `system` and
`system_catalog` namespaces have their count fixed in the registry.

Asking for an existing namespace with a different count fails
(`KVError::BucketCountMismatch`) rather than reopening it with the wrong one. A
request without a count accepts whatever the namespace has. So a namespace that
must be small has to be created by its owner first: a plain
`db.namespace("system_schema")` before the schema store opens would create it
with the default count, and the schema store's open would then fail.

### What `[sharding] num_buckets` means

It is the bucket count of a namespace created without one. Changing it is safe:
existing namespaces keep their count, and only namespaces created later use the
new value.

### Checking the count at open

Because a wrong count loses data silently, the value log refuses to open with
fewer buckets than its directory holds files for
(`ShardedValueLog::open`, `BucketCountMismatch`). Every bucket creates its files
when it is first opened, so the files on disk say how many buckets the
namespace was written with.

A database written before the catalog record held the bucket count cannot be
opened: its catalog has 8 buckets on disk, so the catalog's open fails this
check, and its records have an older layout version. Such a database must be
recreated.

## The result

Measured on a fresh API server (2026-12-12, release build, default 8 buckets):

| What is open | Open descriptors |
|---|---:|
| A fresh server (eight namespaces) | 58 |
| plus a uuid-keyed document store with three field indexes | +31 (16 for the namespace, 15 for its field indexes and row map) |
| plus a semantic store | +70 |

The same steps held 142, +31 and +112 descriptors with 8 buckets in every
namespace, so a server with these two stores holds 159 descriptors instead of
285.

## What it does not change

- **Locks.** No lock is added or widened. A namespace with one bucket has one
  value-log bucket lock instead of eight; only the namespaces listed above,
  whose writes are rare or come from a single task, get one bucket.
- **The read path.** A point read still hashes the key and reads one bucket.
  Scans and batch reads of a one-bucket namespace use one thread instead of
  eight, which matters only for large namespaces, and none of the one-bucket
  namespaces is large.
- **Search.** The namespaces a search reads (`_sparse_vector`, `_dense_vector`,
  `system_qemb_cache`, the store itself) keep the default count.

## Not part of this design

- **Holding no files for an empty bucket.** An empty L1 file is already
  answered by its empty bloom filter without being read, so its handle could be
  opened on the first flush instead of at open.
- **Fewer field-index files.** A field index holds 4 files, and a store with
  uuid, u128 or str keys 3 more for its row map. One bitmap store and one keymap
  per namespace, instead of per field, would make that 7 per store whatever the
  number of fields.
