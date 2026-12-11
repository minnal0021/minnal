# Per-namespace bucket counts

Status: design, for review. Nothing here is built.

## The problem

Every namespace in a minnal database is split into **buckets**. A key's bucket
is chosen by hashing the key's first 8 bytes, and each bucket has its own LSM
level-1 file and its own value log. Buckets exist for parallelism: writes to
different buckets do not wait on each other's value-log lock, compaction merges
each bucket separately, and batch reads and scans read the buckets on parallel
threads.

Each bucket holds two files open for as long as its namespace is open: the L1
file and the value log's active segment. Once a namespace has data, a bucket
can also keep up to 32 older value-log segments open for reading. Every
namespace has the same number of buckets, `[sharding] num_buckets`, which is 8
by default. So each namespace holds at least 16 files open from the moment it
is opened, even when it is empty.

That adds up quickly, because the engine and the document store run many
namespaces of their own. Measured on a fresh API server (2026-12-12):

| What is open | Namespaces | Open descriptors |
|---|---:|---:|
| A fresh server: `default`, `system`, `system_catalog`, `system_schema`, `system_namespace_maintenance`, `system_lifecycle_audit`, `system_metrics`, `system_pending_vec_index` | 8 | 142 |
| One document store with three field indexes | 1 | +31 (16 for the namespace, 15 for the field indexes) |
| One semantic store: the store plus `_sparse_vector`, `_sparse_vector_meta`, `_dense_vector`, `_ivf_centres`, `_ivf_postings`, `_ivf_journal` | 7 | +112 |

The default per-process limit on open files is 256 on macOS. So on a Mac the
first semantic store's creation failed with `Too many open files`, and the
lifecycle governor parked it. The engine now raises that limit when it opens
(`support/open_file_limit.rs`), which unblocks macOS. But the count itself
still grows by 16 for every namespace, and most of those descriptors belong to
namespaces that hold a few kilobytes.

## Which namespaces need eight buckets

Buckets pay off only for a namespace with many concurrent writes, large merges
or large batch reads. Most of the engine's own namespaces have none of these:

| Namespace | What it holds | Write rate | Buckets needed |
|---|---|---|---|
| `system_catalog` | one record per namespace and field | a few per store create or drop | 1 |
| `system_schema` | one record per store | a few per schema change | 1 |
| `system_namespace_maintenance` | one record per index job | a few per job | 1 |
| `system_lifecycle_audit` | one record per lifecycle event (TTL) | a few per event | 1 |
| `system_metrics` | one sample per scope per interval (TTL) | one batch per interval, from one task | 1 |
| `system_partition_history` | recall checks and rebuilds (TTL) | rare | 1 |
| `{ns}_ivf_centres`, `{ns}_ivf_postings`, `{ns}_ivf_journal` | a store's vector partition | partition maintenance only, under its own lock | 1 |
| `system_pending_vec_index` | the embed queue: every queued document's text | every document write | default |
| `system_qemb_cache` | query embeddings (TTL) | every search that misses | default |
| `system` | engine-internal shared data | low | 1 |
| `default`, the stores, `_sparse_vector`, `_sparse_vector_meta`, `_dense_vector` | users' data and the vector index | every write; large scans | default |

With one bucket for the namespaces marked 1, a fresh server holds about 30
descriptors instead of 142, and a semantic store adds about 70 instead of 112.

## The design

### A bucket count per namespace

The bucket count is already a property of each namespace's store, not of the
database: `KVStore::open_with_ttl` builds its LSM tree and value log from the
`LSMConfig` it is given, and everything below it (point reads, batch reads,
scans, GC, compaction) asks its own value log or tree how many buckets it has.
Today every store is handed the same config. The change is to hand each store
its own count, and to remember it.

A namespace's bucket count is chosen **when it is created** and never changes
afterwards, because a key's bucket depends on the count: opening a namespace
with a different count would look every key up in the wrong bucket and find
nothing, silently.

### Where the count is kept

The count is kept in the system catalog, beside the namespace's id and TTL
settings, as its own record: `buckets/{ns_id}` → the count. A namespace with no
such record has the database's default count. That covers every namespace
created before this change, so existing databases open unchanged, with no
migration.

A separate record rather than a new field in the namespace record (`ns/{name}`)
is what keeps old databases readable: the namespace record is an rkyv layout,
and adding a field to it changes its bytes.

The catalog itself is the exception: it is opened before any catalog record can
be read. Its count is detected from its directory (the highest value-log bucket
file present, which `Database::detect_bucket_count` already does for the
default namespace). A new database creates it with 1 bucket.

### Checking the count at open

Because a wrong count loses data silently, opening a namespace checks its
recorded count against its directory: the number of value-log bucket files and
L1 files present must not exceed it. A mismatch fails the open with an error
naming the namespace, rather than serving reads from the wrong buckets.

### Choosing the count

The engine gets one new option when a namespace is created:
`AsyncDb::namespace_with(name, NamespaceOptions { buckets })` (and the TTL
variant takes the same options). `AsyncDb::namespace(name)` keeps using the
database's default. Asking for an existing namespace with a different count is
an error, never a silent re-open.

The namespaces that need few buckets are all named by the engine or the
document store, never by users, so the choice lives where each is created:
`SchemaStore` for `system_schema`, the lifecycle records for
`system_namespace_maintenance` and `system_lifecycle_audit`, the metrics
recorder for `system_metrics`, and `vector_kv::create_vector_namespaces` for
the three partition namespaces. Users' stores keep the default.

### What `[sharding] num_buckets` means after the change

It becomes the bucket count for **new** namespaces. Today it cannot be changed
once a database has data (a changed value is ignored with a warning), because
every namespace must share it. With the count recorded per namespace, changing
it is safe: existing namespaces keep theirs, and only namespaces created later
use the new value.

## What it does not change

- **Locks.** No lock is added or widened. A namespace with one bucket has one
  value-log bucket lock instead of eight; only the namespaces chosen above, whose
  writes are rare or come from a single task, get one bucket.
- **The read path.** A point read still hashes the key and reads one bucket;
  with one bucket the hash is skipped in effect. Scans and batch reads of a
  one-bucket namespace use one thread instead of eight, which matters only for
  large namespaces, and none of the one-bucket namespaces is large.
- **Search.** The namespaces a search reads (`_sparse_vector`, `_dense_vector`,
  `system_qemb_cache`, the store itself) keep the default count. The partition
  namespaces are read only when a partition loads and when maintenance runs.

## Not part of this design

- **Holding no files for an empty bucket.** An empty L1 file is already
  answered by its empty bloom filter without being read, so its handle could be
  opened on the first flush instead of at open. Worth doing only if the counts
  above are not enough.
- **Fewer field-index files.** A field index holds 4 files, and a store with
  uuid, u128 or str keys 3 more for its row map. One bitmap store and one keymap
  per namespace, instead of per field, would make that 7 per store whatever the
  number of fields. A separate change.

## Decisions for review

1. **Which namespaces get one bucket.** The table above proposes the system
   namespaces except the embed queue and the query-embedding cache, and the
   three partition namespaces. Should the embed queue and the cache also drop to
   fewer buckets (2 or 4), since one bucket would put every enqueue or cache
   write behind one lock?
2. **Where the count is kept.** A separate `buckets/{ns_id}` catalog record
   (proposed: old databases open unchanged), or a field in the namespace record
   (simpler, but existing databases would have to be recreated).
3. **`[sharding] num_buckets` becomes the default for new namespaces**, and
   changing it is allowed. Or keep refusing a change, as today.
