# Semantic Search Architecture

Semantic search finds the documents whose meaning is closest to a query's, even when they share no words with it. minnal does this in three stages:

1. an external service turns text into vectors, called *embeddings*;
2. minnal compresses those vectors and indexes them as documents are written;
3. a search compares the query's vector with the stored ones in two passes: a fast, coarse pass over many candidates, then a precise pass over the best of them.

This document explains the stages in the order a document goes through them (§1–§4), then where everything is stored (§5), the query cache (§6), how the index is kept up to date and crash-safe (§7), and the settings (§8). Start with the overview below; each later section expands one of its steps.

## How it fits together

**Indexing a document.**

1. A document is written, and minnal queues it to be embedded. The write does not wait for the embedding service (§7).
2. A background worker sends the document's text to the embedding service in one request: the whole text, followed by the text cut into overlapping pieces called *chunks* (§1).
3. The service returns one vector per string. minnal compresses each vector into a short *code* (§2): the whole-document vector at 8 bits per dimension, and each chunk at 1 bit per dimension by default.
4. Each chunk's code is filed in a *posting*, a group of chunks whose vectors are close together (§3). The whole-document code is stored under the document's id.

**Searching.**

1. The query is embedded once, as a single vector, and cached for repeat queries (§6).
2. **Pass 1** reads the postings nearest the query and scores every chunk in them from its short code. Each document scores by its best chunk, and the best 1,000 documents go on to Pass 2 (§4).
3. **Pass 2** rescores those 1,000 documents from their more precise whole-document codes and returns the best 100.

The split into two passes is a trade-off: Pass 1 has to look at many chunks, so it needs codes that are small and fast to score, while Pass 2 looks at few documents, so it can afford precise ones.

---

## 1. Embeddings

### Overview

An embedding is a list of numbers (768 by default) that a model computes from a text, such that texts with similar meanings get vectors pointing in similar directions. minnal does **not** compute embeddings itself. It sends text to an **external embedding service** over HTTP and indexes the vectors that come back, as they are.

> **Companion embedding service:** [minnal0021/embedding_service](https://github.com/minnal0021/embedding_service) is a reference implementation of the service described here. It serves two models over HTTP: **gemma** (EmbeddingGemma-300M) and **qwen** (Qwen3-Embedding-8B).

The service's base URL is `embedding_service_url` under `[semantic_search]` in the config file (default `http://localhost:8001`).

**Each store names its model.** One service can load several models, so minnal names the model on every request. Each store chooses its model in its schema (`vector_index.embedding_model`, for example `gemma` or `qwen`; default `gemma`; lower-cased before use). That name is sent as the `{model}` part of the request path, so it decides which of the service's models embeds the text. The service answers 404 for a model it was not started with. Which build of a model sits behind a name (its quantisation, for example) is the service's choice.

**A store's model never changes.** The same text embeds to unrelated vectors under different models, so every stored vector of a store must come from the same model. That is why a store's model, dimension and chunking are fixed once semantic search is enabled. When a store enables semantic search, the API server embeds a probe text with the store's model and rejects the request (422) if the service does not serve that model, or returns vectors of another dimension. A server can also restrict the models it accepts (`[[semantic_search.supported_models]]`, each with its dimension); without that list it accepts any model the service serves.

### Service interface

Every request carries a list of strings, `payloads`, and the service returns one embedding per string, in the same order. minnal decides what the strings are: it does the chunking itself (`chunking/mod.rs`), and the service embeds exactly the strings it is given, never splitting one. A query is sent as a single string, because queries are not chunked. A document is sent as its whole text followed by one string per chunk, all in one request (§2).

Each model has two endpoints with the same request and response shape. Embedding models of this kind treat documents and queries differently (they are *asymmetric*), so the endpoint says which kind of text is being sent. `{model}` is the store's `embedding_model`:

| Method & path | Purpose |
|---|---|
| `POST {base_url}/embedding/{model}/document` | Embed document payloads (indexing). |
| `POST {base_url}/embedding/{model}/query` | Embed query payloads (search). |

**Request body** (`application/json`):

```json
{
  "payloads": ["first text to embed", "second text", "..."],
  "dimensions": 768
}
```

| Parameter | Type | Meaning |
|---|---|---|
| `payloads` | array of strings | One entry per text to embed. Order is significant — the response must preserve it. |
| `dimensions` | unsigned integer | The embedding dimensionality minnal expects back, taken from `embedding_dim`. Every returned vector must have exactly this length. |

**Response body** (`application/json`):

```json
{
  "embeddings": [[0.0123, -0.0456, ...], [0.0789, 0.0011, ...]]
}
```

| Field | Type | Meaning |
|---|---|---|
| `embeddings` | array of `f32` arrays | One vector per input payload, in the **same order** as `payloads`. Each vector must be L2-normalised and of length `dimensions`. |

minnal checks every response:

- a different number of embeddings from the number of payloads sent is an error (`CountMismatch`);
- a vector whose length differs from `dimensions` is an error (`DimensionMismatch`);
- an answer other than 2xx becomes a `Status` error carrying the service's `detail` message, for an unknown model `Unknown model 'foo'; available: gemma, qwen`;
- extra fields in the response are ignored.

An empty `payloads` list returns an empty result without any request.

The service must also answer `GET {base_url}/healthcheck`, listing its models and the state of each:

```json
{"status": "healthy", "models": {"gemma": {"status": "ok", ...}, "qwen": {"status": "ok", ...}}}
```

The service answers 503 while *any* of its models is still loading, so minnal looks only at the entry of the model it needs: the model must be listed (`ModelNotServed` otherwise) with status `ok` (`ModelNotReady` otherwise). A response without a `models` map only has to be 2xx. minnal calls this endpoint at startup, then embeds a probe text through both endpoints to check the dimension (see [Embedding service availability](#embedding-service-availability)).

### Embedding dimension

Each store sets the size of its vectors in its schema (`vector_index.embedding_dim`, **default 768**), and minnal sends it as `dimensions` on every request. Nothing else has to match it: a store's postings are grown from its own vectors ([§3](#3-dynamic-partitioning-the-ivf-index)), so a model of any dimension works without preparing anything. The one constraint is that the dimension must be even and at least 8, because codes are computed in a rotated space that needs it (§2, *Random rotation*).

### Normalisation

The service must return every embedding **L2-normalised** (of unit length), both whole-text and chunk vectors. minnal relies on it: the quantisation and the dot-product estimators assume unit vectors, so that a dot product is the cosine similarity. minnal does **not** normalise the vectors it receives.

---

## 2. Dual Quantisation (RaBitQ)

Stored as they are, a 768-dimensional embedding takes about 3 KB (768 32-bit floats), and Pass 1 would have to read and score millions of them. minnal instead stores a short **code** for each vector, computed with **RaBitQ** (`quantisation/rabitq/mod.rs`).

A code describes a vector's difference from a reference vector, its **centre**. That difference is called the *residual*. For a chunk, the centre is the centre of the posting the chunk is filed in (§3); for a whole document, it is the zero vector. The code keeps a few bits per dimension of the residual, plus a few numbers that let a search estimate the vector's dot product with the query straight from the code, with a known bound on the error. Fewer bits per dimension make a smaller code that is faster to score, and a coarser estimate.

Each document gets two kinds of code, one for each pass of a search. Both come from a **single embedding request** per document: the worker sends the ordered list `[whole_text, chunk₀, chunk₁, …]`, and the service answers in the same order.

### MultiBit (dense, whole-document)

The first embedding in the answer is the whole document's. It is quantised to 8 bits per dimension (the `MultiBit` style): about 768 bytes at 768 dimensions instead of about 3 KB, a 4× reduction. It is stored in the **dense namespace** (`{ns}_dense_vector`) under the document's id, so Pass 2 can fetch it directly.

Its centre is the **zero vector**, so the code depends on no posting. It never has to be re-encoded when the partition changes, and one estimator scores every candidate.

### Chunk codes (sparse, sliding-window chunks)

The rest of the answer is the document's chunks. minnal splits the text into sentences and groups them into overlapping windows: `window_size` sentences per chunk (default 4), each window starting `sliding_size` sentences after the previous one (default 2). Each chunk's embedding is filed under its nearest posting (§3), and its residual against that posting's centre is quantised at the store's **Pass-1 width** (`vector_index.quantisation.pass1_bits`):

- **1 bit** per dimension by default (`SingleBit`: the sign of each dimension), 96 bytes at 768 dimensions, a 32× reduction;
- or **2 or 4 bits** (`BitPlanes`: a multi-bit code stored as bit planes, plane `j` holding bit `j` of every dimension), 192 or 384 bytes.

The codes are stored in the **sparse namespace** (`{ns}_sparse_vector`) under keys `posting_id (4 bytes, big-endian) ‖ doc_id`, so all of a posting's chunks sit together and are read with one prefix scan. The width is chosen when semantic search is enabled and fixed after that. Wider codes place chunks in the right posting more often and give Pass 1 a better candidate list, at a cost in search latency and storage ([§3.6](#36-parameters), *Choosing a Pass-1 width*).

A third namespace, **`{ns}_sparse_vector_meta`**, records which postings hold each document's chunks, and how many. Deletes and updates use it to find the document's old chunk keys, and each posting's size is counted from it when the partition loads. A search reads it only to score the chunks of documents it did not find through a posting (*Ranking by the best chunk*, §4).

### The `VectorIndex` struct

Every code, of either kind, is stored as a `VectorIndex`:

| Field | Purpose |
|---|---|
| `cluster_id` | The IVF posting this entry is filed under (its key prefix) |
| `centre_id` | The centre the code was encoded against. A code is always decoded through it, never through the posting it is filed under, so maintenance can move a code between postings without re-encoding it |
| `packed_vector` | Packed codes (768 dimensions: 96 bytes `SingleBit`, 192 or 384 bytes 2- or 4-bit `BitPlanes`, 768 bytes 8-bit `MultiBit`) |
| `addition_factor` | Scalar correction coefficient for distance estimation |
| `scaling_factor` | Scalar correction coefficient for distance estimation |
| `error_bound` | Theoretical max deviation of estimated dot product from true dot product |
| `quantisation_style` | `SingleBit` or `BitPlanes { number_of_bits }` (chunk codes), `MultiBit { number_of_bits }` (whole-document codes) |

### Random rotation

A low-bit code estimates best when a residual's size is spread evenly over the dimensions. Some models concentrate it in a few dimensions (qwen does), which biases the estimate. So, as in the RaBitQ paper, codes are computed in a randomly rotated space, which spreads it out:

- Before quantising, every residual is rotated by one orthogonal transform `P`, seeded per store (`vector_index.quantisation.rotation_seed`). It is a fast Walsh–Hadamard-based rotation (`quantisation/rotation.rs`) that handles 768 dimensions without padding.
- Each query is rotated once per search, before it meets the codes.
- A rotation preserves dot products, so the estimators' formulas are unchanged; only their inputs are rotated. Choosing the postings to read, and the dot product of the query with a centre, stay in the original space.

The rotation is part of the stored format, which is why `embedding_dim` must be even and at least 8.

---

## 3. Dynamic Partitioning (the IVF index)

Pass 1 of a search (§4) looks for the chunks nearest the query. Comparing the query with every chunk would be exact, but its cost grows with the store, and a store of a million documents holds several million chunks. Like most vector indexes, minnal avoids that by sorting the chunks into groups of nearby vectors ahead of time, and reading only the groups nearest the query at search time. An index built this way is called an **IVF** (inverted file) index.

Searching such an index is simple. The hard part is keeping the groups good while documents are added and deleted, without stopping searches or writes. This section builds that up in order:

- the idea, and the terms the rest of the section uses (§3.1);
- why every store makes its own groups (§3.2);
- how the groups grow and shrink as documents arrive and leave (§3.3);
- how a store can be regrouped in one go (§3.4);
- how all of this stays correct through crashes and concurrent searches (§3.5).

After those come the settings (§3.6), the trade-off behind each choice (§3.7), where minnal differs from the published design it follows (§3.8), and the endpoints for watching a partition (§3.9).

The design follows LIRE (Lightweight Incremental REbalancing), the update protocol of the SPFresh vector index (see [Acknowledgements](#acknowledgements)). The study behind the numbers in this section (the simulations, every gate run and the alternatives that were rejected) is in [`Dynamic-RaBitQ-Index-Design.md`](Dynamic-RaBitQ-Index-Design.md).

### 3.1 The idea: read only the nearest groups

For Pass 1, a document is stored as a set of **chunks**: one embedding per sliding-window piece of its text (§2, *Chunk codes*), each compressed to a **code** of 1, 2 or 4 bits per dimension (the store's Pass-1 width). In this section "chunk" always means that embedding, never the text. The index groups embeddings and does not store the text.

The groups are called **postings**. Every chunk is in exactly one posting, and the chunks of one document can be in different postings. Each posting has a **centre**: a vector that stands for the middle of its group, kept in the store's centre table (`{ns}_ivf_centres`). The centres are used twice:

- **To file a new chunk.** A new chunk goes to the posting whose centre is nearest to it.
- **To search.** A search measures the distance from the query to every posting's centre and reads only the nearest postings: the `max_probes` nearest (default 256), or every posting in a store that has fewer, and more only when those hold too few documents (below).

Reading a posting is a scan of one key prefix, the posting's id as 4 big-endian bytes, because its chunks are stored under `posting_id ‖ doc_id` keys in `{ns}_sparse_vector`. Each such key is an **entry**, and it holds all of one document's chunks in that posting. Search cost is counted in entries read.

The chunks nearest a query are usually in the postings whose centres are nearest to it, but not always. A chunk at the edge of its posting can be close to the query even though its posting's centre is not. So a search that reads fewer postings is faster but finds a little less. Two measures describe this trade-off:

- **Read share** is the number of entries a search reads, as a share of all the entries in the store. Partitions are compared at equal read shares, because any partition finds more by reading more.
- **Recall@10** is the share of the true top 10 that a search returns. The true top 10 is the same two-pass ranking computed exactly, on full-precision vectors, over every chunk, so recall@10 measures what partitioning and probing lose. **nDCG** (normalised discounted cumulative gain) measures something different: it scores the final ranking against human relevance judgements.

The number of postings a search reads only bounds its work if postings stay about the same size. Each store therefore aims for a **target posting size** (`target_posting_size`, default 128 chunks):

- a posting that grows past twice the target (the **split limit**, 256 chunks) is split in two;
- a posting that shrinks to `round(split limit × merge_ratio)` chunks or fewer (the **merge limit**, 22 chunks) is merged into a neighbour.

§3.3 explains both.

Finding the nearest centres is an exact scan of all of them; nothing is pruned or approximated. Its cost is T × C × D (query vectors × postings × dimensions). Production sends one query vector, so the cost is one pass over the centres: about 9 µs at 256 postings, growing linearly with their number. `min_probes` (default 1) is a floor for a request that lowers `max_probes`. The number of entries in each posting is kept exactly in memory: it is loaded from `{ns}_sparse_vector_meta` at startup and updated by every write.

`max_probes` counts postings, but Pass 1 wants documents: `first_pass_top_k` of them, or of the documents a predicate matches. Postings holding long documents, a request that lowers `max_probes`, or a predicate whose matches are filed far from the query can leave the nearest `max_probes` postings with fewer. A store's `probe_strategy` decides what happens then. Under `adaptive` (the default) the search reads on, nearest first, until it has `first_pass_top_k` documents or has read `probe_ceiling` postings (default 4,096); under `fixed` it stops at `max_probes`. §4, *Reading on*, gives the rules. Where the nearest postings already hold enough, the two read the same postings.

### 3.2 Why each store grows its own partition

Groups only help if they match the store's own text. One fixed set of 256 centres, fitted on general text, put 43% of SciFact's documents (a dataset of scientific claims) into a single group, so a query that read that group read nearly half the index. Postings fitted to the store, and kept small, find more of the right documents per entry read. In a simulation on FiQA (57,638 financial Q&A documents, 173,000 chunks, gemma model), recall@10 after reading 10,000 entries was:

- 0.975 with postings of target 128;
- 0.942 with target 1,024;
- 0.811 with the general-purpose centres.

So minnal prepares, ships and loads no centre file. A store starts with a single posting when it enables semantic search, and grows its partition from its own vectors as documents arrive. Growing needs neither the embedding service nor any stored float vectors, because it works from the codes the store already holds.

### 3.3 Growing the partition: insert, split, reassign, merge

The partition changes in four ways. Inserts happen as part of each write. Splits, reassignments and merges are done by a background **maintenance task**, which a write or delete wakes when it leaves a posting past one of the limits. A posting is *active* while it takes new chunks and is searched; a split or a merge *retires* it, as described below.

```
enable semantic search
        │
        ▼
 one root posting (centre = zero vector)
        │   documents arrive; each chunk goes to its nearest active posting
        ▼
 ┌───────────── background maintenance, per store ─────────────┐
 │  posting > split limit  ──►  SPLIT into two  ──►  REASSIGN   │
 │                                                  neighbours  │
 │  posting ≤ merge limit  ──►  MERGE into a nearby posting     │
 └──────────────────────────────────────────────────────────────┘
        │
        ▼
 optional, by hand: REBUILD (k-means over every stored code, §3.4)
```

**Insert.** A new chunk's embedding is compared with every active posting's centre and filed under the nearest. Its code is written *against* that centre, which means the code records the chunk's difference from the centre. If the chunk takes the posting past the split limit, the write wakes the maintenance task.

**Split.** The store keeps only codes, not the original vectors, so maintenance works from approximations. It rebuilds an approximate vector for each chunk of the posting from its code: the chunk's *reconstruction*, which is closer to the original at 2 and 4 bits than at 1. It then divides the posting in two with balanced 2-means: k-means with two groups, plus a penalty that keeps the two halves of similar size. Each half becomes a new posting, centred on the **mean** of its chunks. The old posting is **retired**: it holds no chunks and is never searched again.

One exception: if the smaller half would be at or under the merge limit, the split is refused, and the posting stays whole until its contents change. Without this rule, the next merge would fold the small half straight back and the two would alternate (§3.7).

**Reassign.** A split replaces one centre with two, so some chunks nearby may now be nearer a centre other than their own posting's. After each split, maintenance checks the chunks of the two halves, and of the `reassign_range` (64) postings nearest the old centre, against SPFresh's two conditions:

- a chunk in one of the halves is a candidate if the old centre was nearer to it than its new one;
- a chunk in a neighbouring posting is a candidate if one of the new centres is nearer to it than both the old centre and its own posting's centre.

Each candidate moves to its nearest active posting, which may be the one it is already in.

**Merge.** Deletes and moves shrink postings. A posting at or under the merge limit is folded into the first of the 64 postings nearest its centre that has room, meaning the two together stay under the split limit. The larger of the two is kept, with its centre, and the smaller is retired. A chunk that would end up farther from the kept centre than from its old one is instead filed under its nearest posting.

**A moved chunk keeps its code.** Splits, reassignments and merges all move chunks between postings, and a move changes only the chunk's key: which posting it is filed under. Its code stays as it was, and so does the centre the code was written against (the code's `centre_id`). Search decodes every code through its own `centre_id`, never through the posting it sits in. This has three consequences:

- No maintenance step rewrites a code, or needs the document's text or the embedding service.
- Errors do not build up: re-encoding an approximate code would add a second error on top of the first.
- A moved code is a little less precise than a fresh one written against its new posting's centre would be. The partition endpoint reports this as *centre drift* (§3.9).
- A retired posting's centre must stay stored as long as any code was written against it (§3.7, *Known limitation: centres are never removed*).

Whole-document (Pass 2) codes are written against the zero vector (§2), so they never depend on the partition at all.

![Animated diagram of a store's dynamic partition in two dimensions: chunks are filed under the posting with the nearest centre; when the only posting passes the split limit, 2-means splits it in two and it is retired; a later split of one half lets LIRE's reassignment move a chunk of a neighbouring posting to the new centre that is now nearest to it; deletes shrink a posting to the merge limit and it is folded into the nearest posting with room. No move rewrites a code, so moved chunks keep the centre they were encoded against, and retired centres stay stored](../../../docs/ivf-split-merge.svg)

#### Reading the split-and-merge animation

The animation above plays these rules on a small model of the real code, with the store shrunk so every chunk is visible:

- 2 dimensions instead of 768, so each chunk is a point in a plane;
- a split limit of 8 chunks and a merge limit of 2 (the defaults are 256 and 22).

It loops through 13 steps of about 3 seconds each, and the caption under the plane describes the current step.

**The plane, on the left.** Each dot is a chunk. Chunks never move in the plane. What changes is the posting a chunk is filed under, shown by its colour.

- A coloured cross is a posting's centre. The tinted area around it is where a new chunk would be filed under that posting.
- A **filled** dot's code was written against its own posting's centre.
- A **hollow** dot has been moved since its code was written, so its code refers to a different centre.
- A dashed ring marks the chunks moved in the current step.
- A small grey × (labelled `c0`, `c1`) is the centre of a retired posting, kept because codes still refer to it.

**The postings, on the right.** Each row is a posting, and its bar shows how many chunks it holds. The merge and split limits are the dashed lines. Under the rows are counters: active postings, retired postings, centres stored, chunk moves so far, and hollow chunks.

What happens, step by step:

- **Step 1: one posting.** The store starts with posting P0, whose centre is the zero vector.
- **Steps 2–3: inserts.** Documents arrive. There is only one posting, so every chunk goes to P0, and every dot is filled because each code was written against P0's centre.
- **Step 4: past the split limit.** The ninth chunk takes P0 over the split limit of 8, and the write wakes maintenance.
- **Step 5: the first split.** 2-means divides P0's chunks into two groups, P1 on the right and P2 on the left, each centred on the mean of its chunks. P0 is retired, and its centre stays as `c0`.
- **Step 6: nothing to reassign.** No chunk is nearer another posting's centre, so nothing moves. Every dot is now hollow: the split moved every chunk to a new posting, but each code still refers to `c0`.
- **Steps 7–8: more inserts.** New chunks are filed under the nearest centre and written against it, so they are filled. One chunk at the top edge is only just nearer P2's centre than P1's. P1 passes the split limit again.
- **Step 9: the second split.** P1 is divided into P3 (below) and P4 (above), and retired; its centre stays as `c1`.
- **Step 10: reassign moves a chunk.** The edge chunk filed under P2 is now nearer P4's new centre than both P1's old centre and P2's own centre. That is the second reassign condition, so the chunk moves from P2 to P4.
- **Step 11: deletes.** Documents are deleted, and P3 shrinks to 2 chunks, the merge limit.
- **Step 12: merge.** P3 is folded into P4, the nearest posting with room (2 + 5 is under 8). P4 is the larger, so it keeps its centre, and P3 is retired.
- **Step 13: the end state.** Three active postings serve searches. The retired postings hold nothing and are never read, but their centres stay stored because the hollow chunks' codes still refer to them.

### 3.4 Rebuilding the partition

A posting's centre is set when the posting is created, from the chunks it holds at that moment, and it never moves afterwards. Chunks that arrive later are filed under whichever centre is nearest, even when no centre is near them. So a partition grown one split at a time can trail one fitted to all of its chunks at once, especially when topics arrive one after another. A search that reads the same number of postings then finds fewer of its nearest chunks.

A **rebuild** regroups the whole store in one operation. `POST /admin/indices/{ns}/vector/rebuild` starts it as a background index job; it answers 202, or 409 while another vector job of the store is running. It makes no embedding calls, and it goes through four steps:

1. **Plan.** k-means fits new centres to the reconstructions of every stored chunk: k-means++ on a sample of 50,000 chunks, then 20 Lloyd iterations. It fits as many centres as there are active postings, unless the request body sets `{"postings": n}`.
2. **Publish.** One new, empty posting per centre goes live, and the old postings are marked *draining*. New chunks now go to the new postings.
3. **Copy.** Every chunk is copied to the new posting whose centre is nearest. As with any move, its code is not rewritten.
4. **Retire.** Once the copies are durable, the originals are deleted and the old postings are retired. Their centres stay stored.

Ordinary maintenance then splits any posting that k-means left over the split limit.

A rebuild never runs by itself. To see whether one helps, run a recall check (§3.9) before and after it, with the same seed. Don't use centre drift to decide: a rebuild raises it, because every chunk ends up in a posting whose centre its code was not written against.

![Animated diagram of a rebuild in two dimensions: a partition grown one split at a time has centres that were fixed before later chunks arrived, so a search that reads one posting finds only one of its query's three nearest chunks; the rebuild fits new centres with k-means over every chunk's code, publishes new empty postings while the old ones drain, copies every chunk to its nearest new posting without rewriting its code, and retires the old postings while keeping their centres; the same search then finds all three nearest chunks](../../../docs/ivf-rebuild.svg)

#### Reading the rebuild animation

This animation uses the same model and the same marks as the split-and-merge animation in §3.3. It adds a search:

- The **◇** is a query.
- Its 3 nearest chunks are ringed.
- The posting the search reads is outlined. In this model a search reads only 1 posting, the one whose centre is nearest the query (the default is 256).
- The **query finds** counter on the right shows how many of the 3 nearest chunks are in the postings the search reads.

New centres that k-means has planned, but no posting uses yet, are drawn as dashed crosses. A posting being emptied by the rebuild is marked *draining* in its row. The animation loops through 8 steps of about 3 seconds each.

- **Step 1: a grown partition.** Three groups of chunks arrived one group at a time, and the ordinary rules of §3.3 grew three postings for them: P1, P3 and P4 (P0 and P2 were retired by earlier splits). Each centre was fixed when its posting was created, so the centres no longer sit in the middle of their groups. P4's centre, for example, sits at the top of its chunks, close to P3's.
- **Step 2: the search misses chunks.** The query's nearest centre is P4's, so the search reads P4. Only 1 of the query's 3 nearest chunks is in P4; the other two are in P3, which the search does not read. The counter shows 1 of 3.
- **Step 3: plan.** k-means over every chunk's code fits 3 new centres, the dashed crosses. Nothing has moved yet.
- **Step 4: publish.** Three new postings, P5, P6 and P7, start empty, and P1, P3 and P4 are draining. From now on, new chunks go to the new postings.
- **Step 5: copy.** Every chunk is copied to the new posting whose centre is nearest, so every dot is ringed as moved and the move counter reaches 21. No code is rewritten, so every chunk is now hollow.
- **Step 6: retire.** The old postings are retired. Their centres stay stored, so the store now keeps 8 centres for 3 active postings.
- **Step 7: the search again.** The same search still reads only the posting nearest its query, and now finds all 3 of its nearest chunks.
- **Step 8: the end state.** The rebuild changed which posting holds each chunk, so searches find more. It rewrote no code, so centre drift went up. A recall check is what measures whether a rebuild helped.

### 3.5 Staying correct through crashes and concurrent work

A split, merge or rebuild changes many keys, and the store has no multi-key transactions. Three mechanisms keep the partition correct regardless.

**A journal makes every operation finishable.** Before changing anything, maintenance writes the operation's plan to a WAL-backed journal (`{ns}_ivf_journal`). It then carries the plan out as single-key writes that are safe to repeat, in a fixed order:

1. create the new postings;
2. copy each document's chunks to their destination;
3. make the copies durable (the *barrier*);
4. delete the originals and retire the old postings.

Before anything uses a store's partition (a write, a search, a delete or a rebuild), recovery reads the journal. It finishes every operation that had already published its new postings, and abandons any that had not. A maintenance error makes the next user of the partition run recovery again.

**Copies are durable before any original goes.** Every per-document write of an operation goes to the vector index WAL: the copies, each document's meta, and the deletes of the originals. Each batch of 16 documents is made durable with one fsync of that log before the batch's documents are unlocked. The journal records the copy step as done only after that barrier, so no original is deleted while its copy could still be lost. The vector index WAL also keeps writes in the order they were made, across namespaces, and what survives a crash is always a prefix of it. So if a document's key change survives a crash, the meta change written before it survives too.

**Searches and writes never wait for maintenance.** Each search and each write enters the store's *routing epoch* while it chooses postings and reads or writes them. Entering never waits. When maintenance publishes a new version of the partition, and again before it deletes any original, it waits only for the searches and writes that entered before; new ones go ahead. During a move, a chunk may be in two postings for a short time. MaxSim (§4) keeps each document's best chunk, so a duplicate changes no score.

Dropping a store or its vector index first stops the store's maintenance and waits for the operation in progress.

**Who runs maintenance.** One maintenance task per process serves every store. It works on at most `[semantic_search.maintenance] threads` stores at a time (default 2), and never on one store twice at once. The 2-means runs on the blocking thread pool, and a rebuild's k-means on a pool of its own (`rebuild_threads`, 1 or 2). Neither ever runs on the pool that search scoring uses. Per-document moves run in batches of 16 documents, one batch at a time, because a batch holds those documents' write locks and every write to them waits.

### 3.6 Parameters

Every store owns its partition settings: they are copied into its schema (`vector_index.maintenance` and `vector_index.search`) when it enables semantic search, from the server's `[semantic_search.maintenance]` and `[semantic_search.search_defaults]` (or the built-in defaults). A later change to the server config affects only stores enabled afterwards. A store's search settings can be changed later and overridden per request.

The settings fall into three groups: how large postings are (`target_posting_size`, `merge_ratio`), how maintenance moves chunks (`reassign_range`, `skip_uncertain_moves` and the `split_*` settings of balanced 2-means), and how many postings a search reads (`search.*`).

| Setting | Default | Allowed | What it controls |
|---|---|---|---|
| `target_posting_size` | 128 | 16–65,536 | Chunks per posting the partition aims for; split limit = 2 × this |
| `reassign_range` | 64 | 0–1,024 | Postings near a split re-checked for misplaced chunks (0: only the two halves) |
| `merge_ratio` | 10/118 ≈ 0.0847 | above 0, below 0.5 | Merge limit as a share of the split limit (SPFresh's ratio) |
| `skip_uncertain_moves` | `false` | | Move a chunk only when its code shows it is clearly nearer, by more than the code's error bound |
| `split_samples` | 1,000 | 2–1,000,000 | Balanced 2-means: chunks sampled per iteration |
| `split_init_trials` | 3 | 1–100 | Balanced 2-means: random starting pairs tried |
| `split_max_iters` | 100 | 1–10,000 | Balanced 2-means: iteration cap |
| `split_lambda_factor` | 100 | above 0 | Balanced 2-means: balance weight, λ ≤ 1 / (factor × samples) |
| `search.max_probes` | 256 | 1–4,096 | Postings (clusters) Pass 1 reads: the nearest this many |
| `search.min_probes` | 1 | 1–4,096, at most `max_probes` | Floor on the postings Pass 1 reads |
| `search.probe_strategy` | `adaptive` | `adaptive`, `fixed` | Whether Pass 1 reads on past `max_probes` until it has `first_pass_top_k` documents |
| `search.probe_ceiling` | 4,096 | `max_probes`–4,096 | The most postings an adaptive search reads |
| `search.filter_strategy` | `auto` | `auto`, `exact`, `inline` | How a filtered search applies its predicate (*Predicate filtering*) |
| `search.chunk_weight` | 0 | 0–1 | The share of a result's final score that comes from its best chunk (*Ranking by the best chunk*) |

The `split_*` settings are the values of SPFresh's reference implementation (SPTAG); at the default target a posting being split holds far fewer than 1,000 chunks, so every chunk takes part in every iteration. Two server-only settings sit under `[semantic_search.maintenance]`: `threads` (default 2, 1–64: stores maintained at once) and `rebuild_threads` (default 2, 1 or 2: a rebuild's k-means threads).

#### Choosing a Pass-1 width

A store's chunk codes are 1 bit per dimension by default, or 2 or 4 bits
(`vector_index.quantisation.pass1_bits`, chosen when semantic search is enabled
and fixed for the store's life: changing it means a new store, since every chunk
would have to be embedded again). A wider code reconstructs the chunk more
closely, so maintenance files more chunks in their nearest posting and Pass 1
ranks its candidates better. It also makes every entry read larger.

Measured with `eval_frozen` on FiQA (57,600 documents, 172,998 chunks) at the
default 256 probes, gemma / qwen:

| | 1 bit | 2 bits | 4 bits |
|---|---:|---:|---:|
| Chunks in their nearest posting (grown / after a rebuild) | 90–91% / 91–92% | 94–95% / 96–97% | 97–98% / 99% |
| Pass-1 recall (exact top 1,000 among Pass 1's 1,000) | 0.82 / 0.84 | 0.91 / 0.92 | 0.95 / 0.96 |
| ANN recall@100 (recall, as in §3.1, over the top 100) | 0.986 / 0.988 | 0.988 / 0.991 | 0.989 / 0.991 |
| nDCG@10 | 0.476 / 0.592 | 0.475 / 0.592 | 0.474 / 0.592 |
| Search p50 | 4.1 ms | 3.9 ms | 4.3 ms |
| Search p50 at 512 probes | 5.7–5.9 ms | 5.9 ms | 7.0 ms |
| Pass-1 storage per chunk | 142 B | 238 B | 430 B |

On SciFact and FiQA, nDCG and recall@10 are the same at every width (every paired
difference within ±0.003, its 95% interval including zero, from 64 probes up):
Pass 2 rescores the candidates and recovers what a coarse Pass 1 ranks low. So:

| Width | Choose it when |
|---|---|
| **1** (default) | Ranked document retrieval where Pass 2 decides the final order; large stores where Pass-1 storage matters |
| **2** | Pass 1's candidate list itself matters: a small `first_pass_top_k`, long result lists (recall@100 and beyond), or stores that are rebuilt often (a FiQA rebuild took 95 s against 145 s at 1 bit). Search latency within 4% of 1 bit, 1.7× Pass-1 storage |
| **4** | Placement matters most: near-duplicate or entity matching, short records whose chunk and document are nearly the same text, stores where misplaced chunks cost many extra probes. +4–5% search latency at 256 probes (+20% at 512), 3× Pass-1 storage, +20% indexing time |

Since the width is fixed, try it on a sample: build a test store at each width
and compare the recall check (§3.9) and search latency at the store's
`max_probes`. The full measurements are in
[`Pass1-Latency-And-Code-Width-Design.md`](Pass1-Latency-And-Code-Width-Design.md),
*Part B as built*.

### 3.7 Design choices and trade-offs

Each row below is one design choice: what it buys, and what it costs. Recall differences are given in points of recall@10 (0.01 is one point), compared at the same read share (§3.1).

Measured on SciFact (5,183 documents, about 23,000 chunks) and FiQA, with the gemma and qwen embedding models, in three insertion orders (file order, random order, and topic by topic). "Static k-means" is a partition fitted once on all the full-precision vectors, with the same number of postings: a strong fixed baseline.

| Choice | What it gains | What it costs |
|---|---|---|
| **Grow from one posting**, no seeding phase | Searchable from the first document; nothing to prepare; handles growth, topic drift and deletes the same way | Postings are placed one split at a time, so the partition trails static k-means. On FiQA recall@10 is 0.4–1.0 points behind at a 5% read share; on SciFact 0.9–1.8. Seeding with k-means on the first floats gained at most 0.3 points, for about 90 MB of staged floats |
| **Target 128 chunks** | More recall per millisecond than 256 (FiQA: 0.971 against about 0.966 at 3.7 ms) | About twice as many postings, so twice the probes to read the same entries (603 against 293 at 70,000 entries, about 3.5 µs each: p50 14.9 ms against 13.8 ms) and more splits while indexing |
| **Mean centres**, not SPFresh's medoid (the member nearest the mean) | With 1-bit codes a medoid is one member's noisy reconstruction, and the partition fragments (FiQA: 12,000–24,000 postings, recall@10 0.58–0.69 at a 1% read). The mean averages the noise away, and beat the medoid even on exact vectors | None measured |
| **Codes for maintenance**, no stored floats | No float copy of the store (FiQA: about 23 MiB of 1-bit codes, 39 or 71 MiB at 2 or 4 bits, instead of about 506 MiB of floats). A k-means on 1-bit reconstructions matched one on floats (recall@10 0.978 against 0.976) | Each split decides from approximate vectors, so at 1 bit about 9–10% of chunks end up outside their nearest posting (1–3% at 4 bits). On SciFact and FiQA this changed neither nDCG nor recall@10 (*Choosing a Pass-1 width*) |
| **Codes keep their centre** when moved | No re-encoding, no embedding calls, no compounding error (re-encoding from a 1-bit code measured 0.861 against 0.918) | A moved code is a little less precise than a fresh encode against its new posting's centre. This is reported as *centre drift*; no ranking cost from it has been measured |
| **No replicas** (each chunk in one posting) | One write per chunk; SPFresh's 4–5 copies per chunk cost 15–20 key moves per insert | None measured: replicated partitions lost to unreplicated ones of the same size |
| **Reassignment over 64 neighbours** | SciFact's gap to static k-means at a 5% read narrowed from up to 3.5 points to under 2; when topics arrive one at a time, recall@10 at a 1% read rose by up to 10 points | About 2 key moves per inserted chunk (1.9–2.2 in random order, up to 2.8 topic by topic); FiQA indexing (embedding excluded) 47 s against 35 s without it, about 0.2 ms per document beside an embedding call of about 100 ms |
| **Eager merges**, with refused splits | A small posting is merged as soon as it appears, instead of costing a probe on every query that reaches it | Needs the refused-split rule: on SciFact, 2-means split a 262-chunk posting into 259 and 3, the merge sent the 3 back, and the two alternated about 900 times in one pass. A refused posting stays a little over the split limit until its contents change |
| **Error-bound gate off** by default | Keeps recall when topics arrive one at a time | On, it saves 12–17% of key moves for up to 0.9 points of recall@10 at a 1% read |
| **Exact scan of every centre** at search and maintenance time | No approximation in the most recall-sensitive step; microseconds at thousands of postings | Linear in the number of postings: at about 100,000 postings (roughly 17 million chunks at FiQA's average posting size) the centres would need an index of their own |
| **Rebuild only by hand** | A rebuild never runs unasked; it costs FiQA 143–151 s on 2 threads | A grown partition can trail a fresh k-means. A rebuild gained up to 4.4 points of recall@10 at a 1% read share and up to 1.3 at 5%; at the default setting nDCG did not change in any run. Use the recall check (§3.9) before and after to see whether it helped |

Deletes do not wear the partition down. Deleting half the documents at random, or whole topics, left FiQA within ±0.8 points of what the partition reached before the deletes. **Known limitation:** SciFact with qwen, after half of its topics were deleted, lost 2.5 points; a small store (87 postings left) is the worst case.

**Known limitation: centres are never removed.** Because codes keep their centre, a centre stays in use as long as any code encoded against it exists, and minnal does not yet remove centres that no code uses any more. Every split adds two and every rebuild adds one per posting. Searches and partition updates do not get slower as they accumulate (a search prepares only the centres its codes use), but each costs about 6 KB of memory at 768 dimensions: about 12 MB for a FiQA-sized store, more for a long-lived store under heavy update or delete churn. Removing unused centres during a rebuild is designed but not built (design doc, *Known limitation: centres are never collected*).

### 3.8 Where minnal differs from SPFresh

Each row is a rule of SPFresh, or of SPTAG, its reference implementation, that minnal changes, and the reason.

| SPFresh | minnal | Why |
|---|---|---|
| Postings hold full vectors | Postings hold 1-, 2- or 4-bit codes; maintenance works on their reconstructions | No float copy of the store |
| A split's centres are medoids | The means of the two halves | Medoids of noisy reconstructions fragment the partition |
| Up to 8 replicas per vector | One posting per chunk | Replicas did not pay at equal entries read |
| Merges are found lazily, when a search probes a small posting | Merges are found eagerly, when a write or delete leaves a posting small | Maintenance sees every size change; a small posting costs a probe on every query reaching it |
| A split always writes both halves | A split whose smaller half is at or under the merge limit is refused | Without it, eager merges and splits undo each other in a loop |
| A posting that will not split is truncated | It is kept whole and tried again when it changes | minnal never drops data |
| Nearest centres found by an approximate graph | Every centre scanned exactly | Microseconds at this scale |
| A moved vector keeps its value | A moved code keeps its `centre_id`; only its key changes | Re-encoding a code compounds its error |
| — | Optional error-bound gate on move decisions | Uses the `error_bound` every code already stores |

### 3.9 Watching the partition

These endpoints show the state of a store's partition, and let you judge whether a rebuild would help.

| Endpoint | Shows |
|---|---|
| `GET /admin/indices/{ns}/vector/partition` | Postings, entries, posting-size spread, splits, merges and key moves since start, and a running rebuild's progress. With `?codes=true` it also reads every code to report centre drift and the mean error band |
| `GET /admin/indices/{ns}/vector/postings` | Every posting with its size, state, centre, parent and how it was created (`root`, `split`, `rebuild`); cursor-paginated, `?state=` filters |
| `GET /admin/indices/{ns}/vector/centres` | Every centre's metadata (the postings that name it, their state, its norm; never the vector). With `?codes=true` it reads every code to count the codes still encoded against each centre, and how many centres nothing uses |
| `GET /admin/indices/{ns}/vector/recall-check` | How much of a full read's top 10…100 a normal search finds among the postings it reads, on a sample of real queries from the query-embedding cache (or, with fewer than 20 cached, stored chunks). Verdict `read_in_full`, `ok`, `below_target` (overlap@10 under `min_overlap`, default 0.95) or `empty` (no chunks stored). Pass the same `seed` before and after a rebuild to compare |
| `GET /admin/indices/{ns}/vector/history` | Past recall checks, `?codes=true` reads and rebuilds (kept `partition_history_ttl_secs`, default 30 days) |
| `POST /admin/indices/{ns}/vector/rebuild` | Starts a rebuild (body optional: `{"postings": n}`) |

Use the recall check, not centre drift, to decide on a rebuild. Drift measures how precise the codes are, and a rebuild makes it higher (every code ends up in a posting with a new centre). What a rebuild changes is which postings hold which chunks, and that is what the recall check measures. A low overlap that does not rise after a rebuild means `max_probes`, not the partition, is the limit.

---

## 4. Two-Pass Search Execution

A search embeds its query once, then narrows the store down in two passes (`service/mod.rs`). Pass 1 scores the chunks of the nearest postings from their short codes and keeps the best `first_pass_top_k` documents (default 1,000). Pass 2 rescores those documents from their whole-document codes and returns the best `top_k` (default 100). This section first explains why the work is split this way, then follows a query through both passes.

### Why two passes?

Pass 1 has to consider a large share of the store, so it works on the chunk codes. At 1 bit per dimension they are small, and a posting's codes are stored together, so each posting is read with one prefix scan. Their scores are coarse, but good enough to narrow millions of chunks down to about 1,000 candidate documents. 2- and 4-bit codes rank those candidates better, at a higher scan cost (§3.6, *Choosing a Pass-1 width*).

Pass 2 only needs the candidates. It fetches their whole-document codes by document id, and their 8 bits per dimension give the final ranking a low quantisation error.

### Following a query

1. **Embed the query.** minnal looks the query up in the query-embedding cache (§6). On a miss, it sends one request to `/embedding/{model}/query` with the whole query as its only payload, and caches the result. That one vector, `q`, serves both passes; queries are not chunked.
2. **Choose the postings.** Pass 1 measures the distance from `q` to every active posting's centre and takes the `max_probes` nearest (§3.1).
3. **Read them.** `scan_sparse_clusters_batch` reads every chosen posting in one call: the storage engine scans their 4-byte prefixes in parallel, by runs of neighbouring postings, and the value log reads each run of adjacent entries with one `pread`.
4. **Score the chunks.** Holding a scoring permit (*Concurrency*, below), Pass 1 scores the entries in parallel. It splits the work by entries, not postings, because postings vary in size. For each entry it skips a document the filter rejects (*Predicate filtering*, below), estimates each chunk's dot product with `q` from its code, and keeps the entry's best chunk. Entries are scored where the scan left them, without copying.
5. **Group by document.** A document's chunks can sit in several of the postings read. Pass 1 sorts the kept entries by document id and gives each document its best score (*ColBERT MaxSim*, below), then releases its permit.
6. **Read on, if short.** With an adaptive probe, if fewer than `first_pass_top_k` documents were found, Pass 1 reads the next-nearest postings and repeats steps 3 to 5 for them (*Reading on*, below).
7. **Keep the best.** Pass 1 keeps `first_pass_top_k` documents, in no particular order, since Pass 2 reorders them, and drops the scanned data. Those with an entry in the `max_probes` nearest postings are kept first, then the best of the rest by Pass 1's score: a search that read further keeps every document a fixed probe would have handed to Pass 2, so reading on never makes its results worse by Pass 2's score.
8. **Rescore the candidates.** Pass 2 fetches every candidate's whole-document code in one batch read. Holding a permit again, it scores each against `q` in parallel, averages in the best chunk's score from Pass 1 if the store sets a `chunk_weight` (*Ranking by the best chunk*, below), and returns the best `top_k`, best first.

### Reading on (the adaptive probe)

The first round of reading, a **wave**, is the `max_probes` postings a fixed probe reads. A search without a predicate counts every document it finds, and every entry is one document in one posting, so it can size its first wave before reading: it adds the next-nearest postings until their entry counts, held in memory, reach `first_pass_top_k`. A filtered search cannot count its matches ahead and starts with `max_probes`.

After each wave the search counts the documents it has found (with a predicate, the matching ones) and stops if any of these holds:

- it has `first_pass_top_k` of them;
- it has read `probe_ceiling` postings;
- it has read every posting;
- with a predicate under `filter_strategy` `auto`: scoring every match would now cost less than reading on (*Predicate filtering*, below).

Otherwise it reads another wave, sized from what it has seen. The documents found per entry read so far estimate how many more entries the missing documents need, and the wave asks for a quarter more than that. A wave is also never smaller than half of everything read so far, so the total at least grows by half each wave whatever the estimate says, and reaches the ceiling in a few waves. With nothing found yet, that half is the whole wave.

A document with entries in several waves keeps its best chunk score from any of them. When the first wave is enough, which at the default settings it is for every unfiltered search on FiQA, the search reads exactly what a fixed probe reads and keeps its scores where the scan left them.

Each wave's read is an `.await`, so the scoring permit is given back after each wave and taken again for the next. The routing epoch is held across all of them, so every wave sees the same postings. The response reports the outcome in `probe`: postings and entries read, waves, documents found, and `complete: false` when fewer than `first_pass_top_k` were found while unread postings could hold more. Design: `Filtered-Search-Design.md` → Part 2.

### ColBERT MaxSim aggregation (Pass 1)

Pass 1 combines a document's chunk scores with **ColBERT MaxSim**, which in general allows several query vectors:

```
S(q, d) = Σ_i  max_j ⟨q_i, d_j⟩
```

Here `i` runs over the query vectors and `j` over the document's chunks. For each query vector, the document's best-matching chunk counts (the inner `max`), and those bests are added up (the outer `Σ`).

**In production there is one query vector**, the whole-query embedding, so the formula reduces to `S(q, d) = max_j ⟨q, d_j⟩`: a document scores by its single best-matching chunk.

`search()` keeps the general form, which would let a document score by matching several fragments of the query. Splitting queries into fragments was evaluated on BEIR (`query-embedding-report.md`) and lost:

- 4-word fragments carry little meaning on their own, and with a tight first-pass cut they let relevant documents drop out (ArguAna candidate recall 0.870, against 0.991 for the whole query);
- they cost 96 query vectors and 171 probed clusters per query, against 1 and 32;
- sentence-sized query chunks matched the whole query on quality, at extra cost.

So queries are not chunked.

A chunk in a posting that was not read contributes **0** to its query vector's term, rather than −∞, so a document is never penalised for having chunks in far-away postings.

### Dense re-ranking (Pass 2)

Pass 2 scores each candidate against the **single whole-query embedding**, which mirrors the document's single whole-text embedding. There is nothing to combine: each document is scored once by one `MultiBitQuanDotProductEstimator`, so each appears exactly once in the results.

### Ranking by the best chunk

One embedding of a whole text is an average of everything the text says. That suits a document about one thing. It suits a long document about several things less well: a profile listing ten jobs, one of which is exactly what the query describes, scores on all ten. Its best chunk, the passage about that one job, scores high, but by default the final ranking does not look at it. Chunks decide which documents become candidates, and nothing more.

The search setting `chunk_weight`, from 0 to 1, lets the best chunk count:

```
final score = (1 − chunk_weight) × whole-document score + chunk_weight × best chunk's score
```

For example, with a `chunk_weight` of 0.5:

| Document | Whole document | Best chunk | Final score |
|---|---:|---:|---:|
| A: every job loosely related | 0.60 | 0.62 | 0.61 |
| B: one job exactly right, nine unrelated | 0.52 | 0.76 | 0.64 |

By the whole document alone, A comes first. With the best chunk counted, B does. Both numbers estimate a dot product with the same query vector, so they are averaged as they are, with no rescaling. A document with no usable chunk code keeps its whole-document score.

**The default is 0**, which ranks by the whole document alone and reads nothing extra. Whether another value helps depends on the documents, and `best-chunk-ranking-study.md` measures four cases. Try it on your own data, per request, before setting it on a store.

Two details follow from where the chunk scores come from:

- **An indexed search uses Pass 1's score**, so the weight costs it nothing. Pass 1 has seen only the chunks in the postings it read. If a document's best chunk lies in a posting further away, a lesser chunk stands in for it and the document scores a little lower than it should.
- **The exact path has read no posting** (*Predicate filtering*, below), so it reads each match's chunks: their posting ids from `{ns}_sparse_vector_meta`, then the codes by key. It therefore always uses the true best chunk, and takes longer per match. `auto` allows for that when it chooses a path.

A result's `dot_product` is the final score. Its `error_bound` is still that of the whole-document estimate alone.

### Predicate filtering

A filtered semantic search (`POST /stores/{ns}/semantic-search/filtered`) combines "semantically similar to X" with a condition on fields, such as "`status = 'active'`". The field index evaluates the condition first, and the search receives a membership test, `doc_filter`, an optional closure `Fn(&[u8]) -> bool`.

Pass 1 applies `doc_filter` to each entry before scoring it, so a document that fails the test is never scored and never reaches Pass 2, which does not test it again. Because the test runs before the top `first_pass_top_k` are chosen, it is a **pre-filter**: a selective condition still gets up to `top_k` matching results, rather than whatever survives of an unfiltered top 100.

Pass 1 still sees only the matches in the postings it reads, and a match whose chunks all lie elsewhere is never found. An adaptive probe counts only matches toward its target, so it reads on until it has found `first_pass_top_k` of them (*Reading on*, above). When the condition matches few documents, even reading on would read most of the store to find them. So the search can take the **exact path** (`service/exact.rs`) instead:

1. The matches' keys are read from the test, sorted.
2. Their whole-document codes are read by key, 2,048 at a time.
3. Each is scored with Pass 2's estimator, and the best `top_k` are returned. With a `chunk_weight`, each match's chunk codes are read and scored as well.

It reads no posting. Without a `chunk_weight` it needs no routing epoch either, since whole-document codes do not depend on the partition; where a document's chunks are stored does, so with one it holds the epoch as any search does. Its result is the true top `top_k` of the matches under Pass 2's score.

Which path a search takes depends on the condition's match count and the store's `filter_strategy` (`service/filter_plan.rs`):

- A condition matching at most `first_pass_top_k` documents always takes the exact path: Pass 1 would have nothing to choose between.
- Above that, `exact` and `inline` take that path. `auto`, the default, estimates both costs and takes the cheaper. The exact path costs a fixed time per match, and more when a `chunk_weight` makes it read chunks. The inline path costs a fixed time per entry read, and with the matches spread evenly it must read about `first_pass_top_k × entries ÷ matches` entries to find enough, at least `max_probes` postings' worth, plus a Pass 2 over `first_pass_top_k` candidates. So the exact path wins for rare conditions and the inline path for common ones.
- An inline search under `auto` repeats the estimate between waves with the rate at which it actually found matches. When the matches turn out sparser near the query than the even spread assumed, and scoring every match has become the cheaper, it stops reading and takes the exact path; the response reports `inline_then_exact`.

`Filtered-Search-Design.md` gives the design and the measured costs.

How the test is built depends on how many documents match:

- **Up to 10,000 matches:** they are turned into a set of document keys, the cheapest test per candidate.
- **More:** the matches stay the field index's row bitmap, since building a key set would cost a lookup and an allocation per match on every request, before the search starts. Each scanned chunk's document key is turned into its row id and tested against the bitmap. In a `u64` store the row id is the key itself, so there is no lookup; other stores look the key up in the row map.

### Where a query's time goes

Almost all of a warm query's time goes into Pass 1's scan: reading the chosen postings from the storage engine, reading their entries from the value log, then decoding and scoring them. Pass 2 is small and roughly fixed, because it rescores a capped number of candidates. So a search's latency follows the number of entries in the postings it reads, which `max_probes` caps (`probe_ceiling`, for an adaptive search that reads on), times the bytes per entry, which the Pass-1 width sets.

On FiQA (57,638 documents, 173,000 chunks, about 960 postings) at the default of 256 postings, a search reads 28% of the entries and takes about 4.1 ms, not counting the embedding call. Its results are within 0.001 nDCG of reading every posting, at every cutoff from 10 to 100. Small postings that fit the store's own text are therefore the main lever on latency (§3.2).

### Concurrency

Both passes score in parallel on rayon's global thread pool, which every concurrent search shares. That sharing has a hazard: a rayon worker waiting inside a `join` can pick up another search's job, and cannot return to its own search until that one finishes. Under steady load such nestings pile up, and requests stall.

`SCORING_GATE` prevents this. It allows at most 4 scoring sections at a time across the process and admits waiters in arrival order, so a search can be stuck behind at most three others. On FiQA with 32 concurrent clients:

- without a bound, p99 latency was 9.7 s;
- with 4 permits it is 77–85 ms over REST, and no request took over 222 ms even at 64 clients.

Four is where throughput stops rising: from 16 clients up it serves 13–21% more queries per second than 2, and 8 serves at most 2.4% more than 4. The rules for changing it are in `minnal_db/src/semantic_search/service/CLAUDE.md` → *Concurrency: the scoring gate*.

---

## 5. Storage Layout

A store with semantic search keeps its vectors and its partition in companion namespaces beside its documents (`vector_kv/mod.rs`). `{ns}` is the store's name:

| Namespace | Key | Value |
|---|---|---|
| `{ns}_sparse_vector` | `posting_id (4B BE u32) ‖ doc_id` | rkyv `Vec<VectorIndex>` (chunk codes: `SingleBit`, or `BitPlanes` at 2 or 4 bits) |
| `{ns}_sparse_vector_meta` | `doc_id` | `text_hash (8B) ‖ n (2B BE) ‖ n × (posting_id (4B BE) ‖ chunks (2B BE))` |
| `{ns}_dense_vector` | `doc_id` | rkyv `Vec<VectorIndex>` (MultiBit only) |
| `{ns}_ivf_centres` | `centre_id (4B BE)` | the centre, `f32` × D; append-only |
| `{ns}_ivf_postings` | `posting_id (4B BE)` | routing centre, `centre_id`, state (`Active`, `Draining`, `Retired`), parent, origin |
| `{ns}_ivf_journal` | operation id (8B BE) | a maintenance operation in progress (split, reassignment, merge, rebuild) |

Why each is keyed as it is:

- **`_sparse_vector`** keys start with the posting id, so one posting's codes are one key prefix (§3.1).
- **`_sparse_vector_meta`** is the way back from a document to its chunk keys: an update or delete reads it to find and delete the document's old keys. Its chunk counts give each posting's exact size, and its text hash records which text the vectors came from.
- **`_dense_vector`** is keyed by document id, so Pass 2 fetches a candidate's code directly.
- **The three `_ivf_` namespaces** hold the store's partition. They are WAL-backed because, unlike the codes, they cannot be regenerated by embedding the documents again.

---

## 6. Query Embedding Cache

Embedding a query is a network call, so query embeddings are cached in the TTL namespace `system_qemb_cache`, shared by every store. A key is the model name, a zero byte, the dimension (4 bytes, big-endian), then the query text, so stores that use different models, or one model at two dimensions, never share a query's vector. The value is the vector's floats, big-endian. Entries expire after `[semantic_search] query_embedding_cache_ttl_secs` (default 86,400 s, one day), and the TTL worker removes them. A miss goes to the embedding service.

**Filling the cache skips the WAL; clearing it does not.** An entry is written with `put_no_wal`. The cache only holds what the embedding service can recompute, so an entry lost to a crash is just a later miss, and skipping the WAL keeps an fsync off the query path, which is what the cache is for.

Clearing the cache (`DELETE /admin/indices/vector/query-cache`) deletes **with** the WAL. The no-WAL entries are written to disk with their namespace's memtable, usually well before the clear, so a clear that skipped the WAL and was lost to a crash would bring back entries the operator had cleared.

---

## 7. Async Write Path & Durability

Vector indexing is **asynchronous and decoupled from document writes**. A document write never calls the embedding service. It durably queues the work, and a background worker does it later. This keeps writes fast, and keeps the store working when the embedding service is slow, restarting or down.

This section follows the path in order: the write (*Write path*), why its two writes are ordered the way they are (*Crash recovery*), the worker that does the embedding (*Background worker*), what happens when the service is unavailable or an entry keeps failing, and how the vector writes are made durable.

### Write path

1. `put` / `kv_put` takes the document's embedding text and queues a `(namespace, doc_id, text)` entry in the `system_pending_vec_index` namespace (durable, WAL-backed), then writes the document. It returns without calling the embedding service. If nothing is queued for the document and its vectors were made from this very text (the meta keeps the text's hash), nothing is queued: a write that changes only other fields costs no embedding.
2. The background worker, `VecIndexWorker`, drains the queue (*Background worker*, below).

The two writes are separate, not one transaction, so their order matters. The next subsection explains why the queue entry always comes first.

### Crash recovery: the queue comes first

A crash can fall between the queue entry and the document. Every write therefore queues **first** and writes the document second, and marks the document as being written from before the first write until the second returns (`InFlightWrites`, below):

| Operation | First write | Second write |
|---|---|---|
| `put` / `kv_put` with embedding text | `Embed` entry with the new text | the document |
| `put` / `kv_put` with empty embedding text, `delete` / `kv_delete` | `Clear` tombstone (then the vectors are deleted) | the document |

A crash between the two writes leaves a queue entry that does **not** describe the document: an embed of text the store never received, or a `Clear` for a document that is still there. It never leaves a changed document with nothing queued. So the queue alone lists every document whose vectors may be out of date, and recovery is simply the worker draining it, as it does after every start. Nothing scans the documents, so restart cost does not grow with the store.

Before acting on an entry, the worker checks whether a write to its document is in progress. If one is, it skips the entry: that write's own queue entry describes where the document is going, and the write wakes the worker when it ends. Otherwise it reads the document's current embedding text and compares (`vector_kv::check_entry_against_document`):

- An `Embed` entry describes the document if its text is the document's text. A `Clear` entry describes it if the document is absent or has no embedding text.
- If the entry does not describe the document, it is rewritten to describe it (an `Embed` of the document's text, or a `Clear`) with a fresh retry count, and carried out on the next pass. The rewrite applies only if the entry is unchanged, so it never replaces a newer write's entry.

Skipping documents with a write in progress is what makes a mismatch mean "a write was cut short". Without it, the worker could read the document between a live writer's two writes and rewrite the writer's new entry back to the old text. Or it could embed a re-index's older copy of the text after completing the writer's entry, but before the writer's document write landed. Either way the new document would be left with the wrong vectors. The same check also corrects entries that a bulk re-index (`reindex-all`) queued from an older copy of a document.

**`InFlightWrites` is not a lock.** Nothing waits on it. A write adds its document (a 64-bit hash of store and key, with a count for concurrent writes) and removes it when the write returns, fails or is cancelled; the worker only looks. Reads never touch it, and stores without semantic search never use it. It holds about 16 bytes per write in progress, and nothing once writes finish.

The crash tests in `vector_kv::tests::crash_audit` check all of this. They crash before every write of an upsert, a delete, a re-embed racing a delete, and a stale re-index entry, under five patterns of which namespaces had been flushed to disk, then restart with the worker alone and check that the vectors match the store. With the check disabled, every scenario fails.

### Background worker

`VecIndexWorker` (`workers/vec_index/`) is a single tokio task. When the database opens it first drains whatever is still queued, which is how work cut short by a crash is redone. After that it is woken by every write, or every 30 seconds if nothing wakes it.

**How it reads the queue.** The worker never reads the queue whole: its values are the documents' texts, and after a bulk load it can hold every document. It works in *rounds*. A round walks each namespace that has queued entries from its first entry to its last, with a cursor per namespace. Each *pass* of a round reads the next page (up to 1,024 entries) of every namespace, and visits the namespaces in turn (round-robin), so no store can starve the others. Another round follows as long as the last one embedded, failed or rewrote anything, so entries that arrived behind a cursor are picked up too.

**What it does with each entry.**

- **Exhausted entries are skipped** (`retry_count ≥ max_retries`). They stay in the queue, and the cursor moves past them, so they never hold up the entries behind them.
- **The rest are embedded**, up to `concurrency` at once, each with one embedding request (whole text plus chunks, `embed_document_floats`).
- **On success**, the worker writes the document's codes to its companion namespaces. Written entries collect in batches of up to 256. Each batch is made durable with one fsync of the vector index WAL, and only then is each of its entries **completed**, that is, removed from the queue. A crash between these steps only means the entry is processed again, with the same result.
- **Completion is conditional.** A pass works from the page it read, so a new upsert or delete of the document can land between that read and the completion. Completion, like the failure bookkeeping, is a single-key read-modify-write (a `merge`) that only acts if the stored entry is still the one the worker took, with the same kind and text:
  - a newer upsert's entry is left for the next pass, so its text still gets embedded (otherwise the entry would be deleted and the old vectors kept);
  - a failure never overwrites a newer entry with the older text;
  - if the entry has become a `Clear` tombstone, the document was deleted while it was being embedded, so the worker deletes the vectors it just wrote and retires the tombstone.
- **`Clear` tombstones.** A delete, or an upsert whose embedding text is now empty, writes a `Clear` entry and then deletes the vectors itself. The worker retires the tombstone by deleting the vectors again (which changes nothing if they are gone) and removing it, unless a new upsert has replaced it meanwhile. An empty-text upsert of a document that never had vectors or a queued entry writes nothing.
- **On failure**, the worker increments the entry's `retry_count`, saves it, and logs a `WARN` with the namespace, document id, attempt number, and whether the entry is now exhausted.

The worker's settings are in the `[vector_index]` table of the config file: `concurrency` (default 6), `max_retries` (default 5) and `retry_wait_secs` (default 2: how long the worker waits after a round with a failure).

### Embedding service availability

An unreachable embedding service is **never fatal**:

- **At startup**, the server calls `GET {base_url}/healthcheck` (each model in use must be listed and ready), then embeds a probe text through both of the model's endpoints and checks the vectors have `embedding_dim` dimensions. If that fails it logs an error and **starts anyway**; the problem shows up later, when the service is called. The background worker starts either way.
- **At query time**, a search that cannot reach the service returns an error to the caller (`EmbeddingFailed`). Nothing crashes, and the index is not touched.
- **At index time**, the worker fails the affected queue entries and retries them on later passes (*Retry & exhaustion*, below). The queue is durable, so no indexing work is lost while the service is down; it drains once the service is back.

### Retry & exhaustion

A failed entry is retried up to `max_retries` times. Each failure increments its `retry_count`, and the worker waits `retry_wait_secs` after a round with a failure. Once `retry_count` reaches `max_retries`, the entry is **exhausted**:

- It is **skipped on every later pass** and **left in the queue** for inspection; it is never deleted automatically.
- Each round logs a `WARN` that *N* entries have reached `max_retries` and are waiting to be dealt with.
- **The document itself is untouched.** It stays stored and readable through normal reads and scans. Only its vectors are missing, so it does not appear in semantic-search results until it is indexed again.

Exhausted entries can be inspected or removed one at a time:

```
GET    /admin/indices/{ns}/vector/queue            → list queued entries (incl. retry_count, last_error)
GET    /admin/indices/{ns}/vector/queue/{doc_id}   → inspect one entry
DELETE /admin/indices/{ns}/vector/queue/{doc_id}   → drop one entry
```

### Recovering exhausted entries (re-indexing)

The queue is keyed by `(namespace, doc_id)`, so each document has at most one entry, which later writes overwrite. Queuing a document again therefore **resets** its entry rather than adding a second one. Every way of queuing it again writes `retry_count = 0`, so an exhausted entry becomes active again and the worker retries it on its next pass:

| Trigger | Endpoint / call | Effect on an exhausted entry |
|---|---|---|
| A fresh write to the same document | `put` / `kv_put` → `enqueue_embed_if_changed` (skips only when nothing is queued) | Overwrites the key → `retry_count = 0` |
| Re-index one entry | `POST /admin/indices/{ns}/vector/queue/{doc_id}/retry` | Resets that entry → `retry_count = 0`, atomically, keeping its kind and text |
| Re-index all failed | `POST /admin/indices/{ns}/vector/reindex-failed` | Resets every exhausted entry in `{ns}` → `retry_count = 0`, the same way |
| Full re-index | `POST /admin/indices/{ns}/vector/reindex-all` | **Deletes** existing exhausted entries, then re-enqueues every document at `retry_count = 0` |

### How the vector writes are made durable

Each write the indexing path makes is as durable as it needs to be, and no more, because every main-WAL write costs an fsync.

**The queue.** Every new entry, retry count and `Clear` tombstone is WAL-backed and survives a crash. Completing an entry is not: it uses `merge_no_wal`, the same conditional removal without a WAL record, so it reaches disk when the queue's memtable is next flushed (within one LSM worker tick, 60 s by default). A completion lost to a crash only brings the entry back, and the document is embedded again with the same text, which is harmless. As a WAL-backed write it would cost one main-WAL fsync per document.

**The codes.** The chunk codes (`{ns}_sparse_vector`) and whole-document codes (`{ns}_dense_vector`) skip the main WAL. They are bulky and can always be recomputed by embedding the document again, so an fsync per chunk, and a second copy of each code in the main WAL, would be pure overhead. They go to a separate log instead, the **vector index WAL** (one per database), with no fsync per write. The worker makes a whole batch durable with one fsync of that log before it completes the batch's queue entries, and after a crash the log's unretired records are replayed. A crash before that fsync can still lose a batch's codes, but its entries were not completed, so the worker embeds them again. The design is in `Vector-Index-WAL-Design.md`.

**The meta.** The worker's write of a document's `{ns}_sparse_vector_meta` entry, which lists every posting holding the document's chunks, is WAL-backed and written before the chunks, so the meta always lists every chunk key that can be on disk. (Partition maintenance writes metas, chunks and deletes to the vector index WAL instead, with one fsync per batch; its journal redoes any step a crash interrupts, §3.5.)

**Deletes.** The deletes that clean up a document's old codes stay **WAL-backed**: the deletes of keys in postings that an updated document no longer uses, and the full cleanup when a document is deleted (`delete_vector` reads the meta to find and delete every chunk key, then deletes the whole-document code). They are tiny, so skipping the WAL would save little. And unlike a lost code, a lost delete would not heal itself: embedding again rewrites the keys the meta lists, but a lost delete leaves an *orphan* key that no meta lists and nothing revisits.

Every one of these writes is safe to repeat, so if a write that spans several namespaces fails partway, a retry always reaches the correct final state.

### Orphaned index entries are filtered at read time

A document and its vectors are separate writes, so they can briefly disagree: during a crash window, or when a delete races the indexer. A search can therefore find a document id that no longer resolves to a document.

The REST API guards against this: it fetches each result's document and drops any that no longer exist (`decode_results` / `hydrate_kv_results`), so an orphaned index entry never shows up as a result. This only filters at read time; it does not delete the orphan. Nothing sweeps for orphans of documents deleted outside these write paths either: a sweep would be destructive and would race the indexer, so the read-time filter handles what a user would see.

### Corrupt vectors

A vector entry whose stored bytes no longer decode is skipped by search and counted (`GET /admin/indices/vector/corruption-metrics`). To repair it, re-index the store (`POST /admin/indices/{ns}/vector/reindex-all`), which embeds every document again.

### Queue entry format

A queue key is the namespace's length (2 bytes, big-endian), the namespace, then the document id's bytes. Rapid writes to one document therefore overwrite one entry, and the worker makes one embedding request for the latest text. A queue value is:

```
0x03 ‖ kind (1 B: 0 = embed, 1 = clear) ‖ retry_count (4 B BE) ‖ error_len (4 B BE) ‖ error_bytes ‖ text_bytes
```

The leading byte is the format version; a value with any other version does not decode. The admin queue listing shows each entry's `kind`.

---

## 8. Configuration

Settings live in two places. The server's config file holds what concerns the embedding service and the server as a whole. Each store's schema holds everything that shapes that store's index, filled from the server's defaults when the store first enables semantic search.

The server's `[semantic_search]` table:

| Parameter | Default | Description |
|---|---|---|
| `embedding_service_url` | `http://localhost:8001` | Base URL of the external embedding service. |
| `query_embedding_cache_ttl_secs` | `86400` | TTL (seconds) for cached query embeddings in `system_qemb_cache`. Default is 1 day. |
| `embedding_request_timeout_secs` / `embedding_connect_timeout_secs` | `30` / `10` | Caps on one embedding request, and on its connect phase. |
| `[[supported_models]]` | none | Optional allow-list (`name`, `dimension`). Without it, any model the service serves. |
| `[maintenance]` `threads` / `rebuild_threads` | `2` / `2` | Stores maintained at once; k-means threads of a rebuild (1 or 2), on a pool of its own. |
| `partition_history_ttl_secs` | `2592000` | How long recall checks, code reads and rebuilds stay in the partition history (30 days). |

The background worker's settings are in `[vector_index]` (§7, *Background worker*).

A store's schema holds its `vector_index` settings. `[semantic_search.maintenance]` and `[semantic_search.search_defaults]` only give the values a schema is filled with when the store first enables semantic search:

| Setting | Default | Description |
|---|---|---|
| `embedding_model` | `gemma` | Model requested from the service on every request (`/embedding/{model}/…`). Fixed once set. |
| `embedding_dim` | `768` | Dimension of the vectors the service returns. Fixed once set. |
| `chunking.window_size` / `sliding_size` | `4` / `2` | Sentences per document chunk, and the step between chunks (queries are not chunked). Fixed once set. |
| `quantisation.pass1_bits` | `1` | Bits per dimension of chunk (Pass-1) codes: 1, 2 or 4. Chosen when semantic search is enabled; fixed once set (see *Choosing a Pass-1 width*, §3.6). |
| `quantisation` (other fields) | 8 bits, zero Pass-2 centre | Pass-2 width and centre, read-only; the rotation seed, fixed once set. |
| `search.max_probes` | `256` | Pass 1 reads the nearest this many postings (every posting of a store with fewer). |
| `search.min_probes` | `1` | Floor on postings read, for requests that lower `max_probes`. |
| `search.probe_strategy` | `adaptive` | `adaptive`: read on past `max_probes` until Pass 1 has `first_pass_top_k` documents; `fixed`: stop at `max_probes`. |
| `search.probe_ceiling` | `4096` | The most postings an adaptive search reads; at least `max_probes`. |
| `search.filter_strategy` | `"auto"` | How a filtered search applies its predicate: by estimated cost, or always `exact` or `inline`. |
| `search.chunk_weight` | `0` | The share of the final score that comes from a document's best chunk; `0` ranks by the whole document alone. |
| `search.first_pass_top_k` | `1000` | Candidates kept after Pass 1 for dense re-ranking. |
| `search.top_k` | `100` | Results returned. |
| `maintenance.*` | see §3.6 | How the store's partition splits, reassigns and merges. |

A store's search settings can be changed later (the `UpdateVectorSearch` schema amendment) and overridden per request.

### Profiling search latency

To see where a search's time goes without an embedding service, run `real_kv_search_profile` (`minnal_db/src/semantic_search/vector_kv/tests/real_kv_profile.rs`, an `#[ignore]`d test). It runs the real two-pass `search()` over a real store, with synthetic vectors and centres but real storage-engine and value-log reads, at several probe counts and chunks per document. It times each phase: choosing postings, Pass 1's scan, Pass 2's fetch, the scoring, and the whole query.

```sh
cargo test -p minnal_db --no-default-features --features doc-store,semantic-search --lib real_kv_search_profile --release -- --ignored --nocapture
```

At 8 chunks per document, Pass 1's scan is 49–76% of `search()`, and grows roughly linearly with the entries scanned. The SIMD dot products are a minority of the cost. Pass 2 rescores a fixed `first_pass_top_k` candidates, so its share shrinks as more is read. Recall and nDCG against entries read are measured separately, on frozen BEIR embeddings, by the evaluations in `semantic_search/eval`.

---

## Key Files

| Component | File |
|---|---|
| Embedding service client + two-pass search | `minnal_db/src/semantic_search/service/mod.rs` |
| Document chunking (sentences into sliding windows) | `minnal_db/src/semantic_search/chunking/mod.rs` |
| RaBitQ quantisation (encode + decode) | `minnal_db/src/semantic_search/quantisation/rabitq/mod.rs` |
| Random rotation | `minnal_db/src/semantic_search/quantisation/rotation.rs` |
| `VectorIndex` struct + `VectorKvStore` trait | `minnal_db/src/semantic_search/index/vector_index.rs` |
| Distance estimators (Pass 1 at any width, Pass 2 multi-bit) | `minnal_db/src/semantic_search/index/distance_estimator.rs` |
| A store's partition (postings, centres, routing epoch) + choosing the postings a search reads | `minnal_db/src/semantic_search/cluster/layout.rs` |
| Split, reassignment, merge, rebuild and their journal | `minnal_db/src/semantic_search/ivf_split/` |
| Recall check and partition history | `minnal_db/src/semantic_search/ivf_split/recall_check.rs`, `minnal_db/src/semantic_search/ivf_split/history.rs` |
| Background maintenance task and crash recovery | `minnal_db/src/semantic_search/workers/ivf_maintenance.rs` |
| Per-store vector-index settings (defaults, validation) | `minnal_db/src/vector_index/vector_settings.rs` |
| Balanced 2-means and k-means | `minnal_db/src/semantic_search/cluster/split.rs`, `cluster/kmeans.rs` |
| Composite key encoding (posting ‖ doc_id) | `minnal_db/src/semantic_search/index/composite_key.rs` |
| Scoring, coarse-assignment and end-to-end benchmarks | `minnal_db/benches/semantic_search/bench_distance_estimation.rs` |
| Vector KV storage (companion namespaces, embed queue, query cache) | `minnal_db/src/semantic_search/vector_kv/` |
| Latency profiling harness (see §8) | `minnal_db/src/semantic_search/vector_kv/tests/real_kv_profile.rs` (ignored test) |
| Embedding worker (rounds, passes, completion batches) | `minnal_db/src/semantic_search/workers/vec_index/` |
| Document store | `minnal_db/src/doc_store/` |

---

## Acknowledgements

### SPFresh

The way each store grows and maintains its partition (§3) follows SPFresh's LIRE protocol: split a posting that grows too large, reassign the nearby vectors the split leaves misplaced, and merge postings that shrink too small, all in place and while the index keeps serving reads and writes. minnal takes LIRE's split, reassignment and merge rules, its reassignment range and merge ratio, and the balanced 2-means parameters of its reference implementation, SPTAG. Where minnal departs from them, and why, is listed in §3.8.

> **SPFresh: Incremental In-Place Update for Billion-Scale Vector Search**
> Yuming Xu, Hengyu Liang, Jin Li, Shuotao Xu, Qi Chen, Qianxi Zhang, Cheng Li, Ziyue Yang, Fan Yang, Yuqing Yang, Peng Cheng, Mao Yang
> *ACM SOSP '23*
> https://arxiv.org/pdf/2410.14452 (the protocol is §3, *LIRE Protocol Design*)

The reference implementation (`ExtraDynamicSearcher.h` for the update protocol, `BKTree.h` for balanced k-means) is part of SPTAG:

> https://github.com/microsoft/SPTAG

### RaBitQ

The chunk and whole-document codes (§2), their error bound, and the random rotation they are computed in come from RaBitQ:

> **RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search**
> Jianyang Gao, Cheng Long
> *ACM SIGMOD '24*
> https://dl.acm.org/doi/10.1145/3654970
