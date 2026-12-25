# List fields: indexing a field that holds several values

A document often has several answers to one question. A person has worked in
more than one industry, an article has several tags, a product comes in several
colours:

```json
{ "text": "...", "industries": ["healthcare", "construction"] }
```

A **list field** is an indexed field whose value is a JSON array. A query can
ask whether the list holds a value, any of several values, or all of them, and
it can ask for the documents where the field is absent.

This document explains how list fields are declared and queried, how the field
index stores them, and how the index stays correct as documents change. It
builds on [`Field-Index-Architecture.md`](Field-Index-Architecture.md), which
describes the field index itself. File names without a crate are under
`minnal_db/src/`.

## Terms used here

- **Field index**: for each value of a field, the set of documents that have it.
- **Bitmap**: a compact set of numbers. The index stores each set of documents
  as one.
- **Row ID**: the number that stands for a document inside a bitmap.
- **Single-value field**: an indexed field that holds one `bool`, `int` or `str`.
- **Absent**: the document has no usable value for the field (*Documents that do
  not say*, below).

## Declaring a list field

An index is a list index when its `list` flag is set:

```json
{ "field": "industries", "index_type": "str", "list": true,
  "description": "Industries the person has worked in" }
```

`index_type` is the type of each element: `str`, `int` or `bool`. Both `list`
and `description` are optional. `list` defaults to `false`. The `description`
is kept with the schema and returned with it, for people and programs that need
to know what a field means; minnal does not interpret it.

When a document is written, its value for a list field must be an array of at
most 64 elements (`MAX_LIST_VALUES`), each of the declared type. A document that
breaks this is rejected. An array may repeat a value; the index lists the
document under it once.

A field is either a list or not. To change it, drop the index and add it again
with the other setting.

## Querying a list field

| Filter | Matches a document whose list |
|---|---|
| `industries CONTAINS 'healthcare'` | has the value |
| `industries CONTAINS ANY ('healthcare', 'finance')` | has at least one of them |
| `industries CONTAINS ALL ('healthcare', 'finance')` | has every one of them |
| `NOT industries CONTAINS 'construction'` | is known, and lacks the value |
| `industries IS MISSING` | is absent: the document does not say |

`IS MISSING` works on single-value fields too. The `CONTAINS` forms are only for
list fields.

The operators `=`, `!=`, `<`, `<=`, `>`, `>=` and `IN` are refused on a list
field, with an error that names `CONTAINS`. Allowing them would give wrong
answers without a warning. The index finds `!=` by joining the documents of every
*other* value, so `industries != 'construction'` would match a person who worked
in both healthcare and construction.

`CONTAINS`, `ANY`, `ALL`, `IS` and `MISSING` are read as operators only where an
operator can stand. They are not reserved words, so a field may still be called
`any` or `missing`.

## Documents that do not say

A document can lack a value in two different ways. An empty list says that
somebody looked and there is nothing: this person has worked in no industry. A
field that is not there says nothing at all. A query must be able to tell the
two apart, so a document is in one of three states for each list field:

| In the document | Meaning | `NOT industries CONTAINS 'construction'` | `industries IS MISSING` |
|---|---|---|---|
| `["healthcare"]` | known | matches | no |
| `[]` | known to be none | matches | no |
| field absent, or `null` | not known | no | matches |

`NOT` considers only documents that have a value for the fields it names. The
same rule holds for single-value fields. It is a sound rule, because a document
that says nothing about construction has not said "no". Its danger is that
those documents drop out of the results unnoticed. `IS MISSING` is how a query
finds them.

A document written before the index existed may hold a value the index cannot
read, such as a string where the index expects a list. Such a value counts as
absent.

### `NOT` around `IS MISSING`

`IS MISSING` has a definite answer for every document, including those with no
value. So when an expression inside `NOT` asks `IS MISSING` about a field, the
documents where that field is absent are considered too. This makes negation
behave as expected:

| Filter | Matches |
|---|---|
| `NOT industries IS MISSING` | documents whose list is known, empty or not |
| `NOT (industries IS MISSING OR industries CONTAINS 'mining')` | known, and without mining |
| `NOT (NOT industries IS MISSING)` | the same documents as `industries IS MISSING` |

## How the index stores it

An index works like the one at the back of a book: for each value it lists the
documents that have it. Nothing stops a document from being listed under several
values, so lists need no new structure for their values. The states *empty* and
*absent* do.

Take four profiles:

| Document | `industries` |
|---|---|
| 1, Asha | `["healthcare"]` |
| 2, Ben | `["healthcare", "construction"]` |
| 3, Chen | `[]` |
| 4, Dana | absent |

With one entry per value, the index would hold only this:

| Entry | Documents |
|---|---|
| `healthcare` | 1, 2 |
| `construction` | 2 |

Chen and Dana are not in it. The index could not tell them apart, or even tell
that they exist.

So each field has two more entries, called **reserved** entries:

| Entry | Documents |
|---|---|
| `healthcare` | 1, 2 |
| `construction` | 2 |
| *(empty)* | 3 |
| *(absent)* | 4 |

Every document is now in the index, and each question has an answer:

| Filter | Finds | Why |
|---|---|---|
| `industries CONTAINS 'construction'` | Ben | listed under the value |
| `NOT industries CONTAINS 'construction'` | Asha, Chen | known, and without the value |
| `industries IS MISSING` | Dana | listed under *(absent)* |

A single-value field has the *(absent)* entry as well. Its *(empty)* entry is
never used.

The index gives each value a **slot**, a number under which the value's bitmap is
stored. Slots are handed out from 0 upwards. The two reserved entries use the two
highest slot numbers and have no value attached, so an industry that happens to be
called "absent" cannot be confused with them. Because they are ordinary bitmaps
in the same file, they are buffered, written, compacted and repaired by the same
code as the rest.

## What a write does

minnal does not update the index during the write itself. The write leaves a note
in the field's queue, and a background worker carries it out a moment later. A
filter can therefore lag a write briefly
([`Field-Index-Architecture.md`](Field-Index-Architecture.md) describes the
queue).

A note says what the field held before and what it holds now. Either side can be
one value, a list, or absent:

- **A new document** is added under each of its values, under *(empty)*, or under
  *(absent)*.
- **A changed document** is moved in one note. When `["healthcare"]` becomes
  `["healthcare", "finance"]`, the worker leaves `healthcare` alone and adds
  `finance`. When a missing field is filled in, the document leaves *(absent)*.
  A write that leaves the field unchanged leaves no note; for a list, changing
  only the order or the repetition of values counts as unchanged.
- **A deleted document** is taken out of every entry it was under, including
  *(absent)*. Otherwise `IS MISSING` would go on finding it.

One note is applied while the worker holds the field's lock, so a query never
sees a document halfway between its old list and its new one.

If the list holds a value the index cannot take, the whole new list is refused
and the document is recorded as a gap in the index, which index health reports
and a repair fixes. The document store checks each document first, so only a
program that uses the storage engine directly can cause this.

The cost of *(absent)* is one queued change for each new document that lacks an
indexed field, and for each such document deleted.

## Building, repairing and recovering

Every other path that fills an index uses the same function to read the field
from a document (the **extractor**), and the same three outcomes:

- **Adding an index** to a store that has documents reads every document, so
  those without the field are listed under *(absent)*.
- **Recovery after a crash** reads again each document written since the last
  index checkpoint and replaces everything the index held for it.
- **Repair and `reindex-all`** do the same for the documents they visit.
- **Expiry** (TTL) removes a document as a delete does.

An extractor returns `Option<IndexValue>`: `None` for absent, one value, or
`IndexValue::List` holding the elements. Extractors for single-value fields are
written as they always are.

## Writes that do not change the text

In a store with semantic search, each document's text is turned into vectors by
an embedding model. This is by far the slowest step of a write. Filling in a list
field on existing documents rewrites every one of them, although their text stays
the same.

So a write whose text is already embedded does not queue it again. The vector
index keeps a hash of the text each document's vectors came from. Before queueing,
the write checks two things, in this order:

1. **Nothing is queued for the document.** A queue entry is removed only once the
   vectors it asked for are safely on disk, so no entry means that the stored
   vectors are complete.
2. **The stored hash equals the hash of the new text.**

If both hold, the write skips the queue. Otherwise it queues the text as usual.

This check has to be part of the write. If the worker made it later, the entry it
is working on would itself be in the queue, and it could not tell vectors that
are complete from vectors that a crash cut short. The check costs two lookups by
key. When it succeeds it saves a synced write to the queue and the embedding.

A reindex of the vectors always embeds again, whatever the hash says. It is also
the remedy after an administrator deletes the queue entry of an embedding that
failed part-way: with the entry gone, rule 1 no longer protects that document.

## How many fields can be indexed

A document store can index up to ten fields (`MAX_INDICES`). The limit is about
cost: every write reads every indexed field from the document, and each field has
its own queue, buffers and files.

The table compares a store with five and with ten indexed fields. Each run wrote
50,000 documents of about 2 KB, then wrote them all again with other values, on
an NVMe disk with 32 CPU threads. Four of the ten fields were lists of one to four
values, and one document in eight lacked any given field. The numbers are means of
three runs:

| | No index | 5 fields | 10 fields | 10 against 5 |
|---|---|---|---|---|
| Inserts per second, 16 clients | 4,262 | 4,039 | 3,866 | −4% |
| Replacements per second, 16 clients | 8,968 | 8,516 | 7,968 | −6% |
| Inserts per second, 256 clients | 32,154 | 31,143 | 30,013 | −4% |
| Replacements per second, 256 clients | 47,573 | 43,782 | 42,890 | −2% |
| Largest index buffer in memory, 16 clients | 0 | 1.3 MiB | 2.7 MiB | twice |
| Index files on disk, 16 clients | 0 | 1.0 MiB | 2.0 MiB | twice |
| Adding the indexes to the 50,000 documents, one after another | | 5.8 s | 11.4 s | twice |

A write spends most of its time waiting for the disk to confirm it, so reading
five more fields costs little. Building is different: each index reads every
document again, so its time grows with the number of fields and of documents.
Larger documents cost more in both cases, because the JSON is read once for each
field.

The measurement is the ignored test `cost_of_five_and_ten_indexed_fields` in
`doc_store/tests/field_count_cost.rs`.

## Files written by an earlier version

An index file written before the reserved entries existed does not say which
documents are absent. Reading it would make `IS MISSING` return too little
without a warning. The index file carries a version number (`VERSION` in
`field_index/blob_store.rs`, now 3), and a store holding files of an earlier
version does not open. There is no migration: load the documents into a new
database.

## Where the code is

| What | Where |
|---|---|
| Value types, `IndexValue::List`, a field's type (`IndexFieldType`) | `field_index/value.rs` |
| Reserved entries | `field_index/typed_index.rs` |
| Applying a change that involves lists | `field_index/dyn_index/changes.rs` |
| `CONTAINS`, `IS MISSING`, and what `NOT` considers | `field_index/query/` |
| The queued changes | `kv_store/index_queue.rs`, `kv_store/writes.rs` |
| The `list` flag in the schema, and the check of each document | `doc_store/schema/mod.rs` |
| Reading a field from JSON | `doc_store/helpers.rs` |
| Skipping the embedding of unchanged text | `semantic_search/vector_kv/queue.rs` |
