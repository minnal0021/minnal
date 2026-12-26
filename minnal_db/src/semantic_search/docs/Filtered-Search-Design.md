# Filtered semantic search: exact scoring, a planner, and an adaptive probe

Status: Parts 1 to 3 are built. A filtered search takes the exact path when
its predicate matches at most `first_pass_top_k` documents, and above that
when the planner estimates it cheaper than reading the index; every search,
filtered or not, reads the index with the adaptive probe unless its store
sets `probe_strategy` to `fixed`. Part 4 is measured: the predicate check is
batched, and reading only the matches' codes (4a), measured in whole
searches, does not pay on FiQA and is not built. Part 5 is measured: a
per-posting record of matches would save little on a store of FiQA's size,
and is not built. The design is complete: every question it raised is
settled under *Decisions*.

A filtered semantic search answers a question like "documents about mortgage
refinancing whose `region` is `EU`". It has two halves. The **predicate**
(`region = 'EU'`) is a condition on indexed fields, and the field index
answers it exactly. The **query** ("mortgage refinancing") is a text, and the
vector index finds documents whose meaning is close to it, approximately.

The hard part is making the two cooperate. The vector index is fast because
it reads only the part of the store nearest the query. The predicate does not
care where a document sits. When the documents the predicate wants are not in
the part the vector index reads, the search returns too few of them, and says
nothing.

This document explains when that happens and proposes how to fix it, in five
parts:

1. **The exact path** (built): when the predicate matches few documents,
   score every one of them and skip the vector index.
2. **The adaptive probe** (built): when it matches many, keep reading the index until
   enough matching documents have been found, instead of stopping at a fixed
   amount. The same mechanism also helps unfiltered searches that come up
   short.
3. **The planner** (built): choose between the two from the number of
   matches, and change its mind mid-search if the matches turn out to be
   somewhere else.
4. **A cheaper check per entry** (measured; the batched check is built).
5. **Knowing where the matches are** (measured; nothing built): whether a
   search can skip the parts of the index that hold no match, and what that
   saves.

Each part builds on the ones before it. One example store runs through all of
them.

## How the vector index is read

A document's text is split into overlapping **chunks** of a few sentences,
and each chunk is embedded as a vector. The store groups similar chunk vectors
into **postings**: each posting has a **centre**, and every chunk is filed in
the posting whose centre is nearest it. A posting holds about 128 chunks, and
is split when it passes 256.

A posting's chunks are stored as **entries**, one per document: an entry
holds all of one document's chunks in that posting, as short codes. A
document with chunks in three postings has three entries. The cost of a
search is counted in entries read.

A search runs in two passes:

- **Pass 1** ranks postings by how near their centres are to the query, and
  reads the nearest `max_probes` of them (default 256). Each posting read is
  a **probe**. Pass 1 scores every entry it reads, gives each document the
  score of its best chunk, and keeps the best `first_pass_top_k` documents
  (default 1,000) as **candidates**. Its scores come from short codes, so they
  are approximate.
- **Pass 2** rescores the candidates from their whole-document codes, which
  are more precise, and returns the best `top_k` (default 100). Pass 2 reads a
  document's code by its key, not through a posting.

A study (`pass2-vs-maxsim-study.md`) found that this ranks as well as scoring
every document's whole-document code, within 0.0004 nDCG@10 on all eight
model and dataset pairs tried. So Pass 1 only needs to put the right
documents among its 1,000 candidates. Pass 2 then puts them in the right
order.

### The example store

The rest of this document uses one store, with numbers rounded so the
arithmetic is easy to follow:

- **100,000 short documents**, each with its chunks in a single posting, so
  the store has 100,000 entries;
- **1,000 postings** of about 100 entries each;
- the default settings: 256 probes, 1,000 candidates, 100 results.

An unfiltered search here reads 256 postings, which is **25,600 entries**,
about a quarter of the store. FiQA, the largest test corpus, is close to this:
57,638 documents in about 960 postings, of which 256 probes read 28% of the
entries.

## How a filtered search runs

A filtered search (`DocStore::search_semantic_filtered`, in
`doc_store/semantic_search.rs`) first evaluates the predicate against the
field index. The field index returns the **matches**, the documents the
predicate accepts, and their exact count, written `|M|`. Then the search goes
one of two ways.

**If `|M|` is at most `first_pass_top_k`, it takes the exact path** (Part 1).
It reads each match's whole-document code by key, scores it as Pass 2 would,
and returns the best `top_k`. It reads no postings.

**Otherwise it filters inline.** It runs the normal two-pass search, reading
the 256 nearest postings. Before scoring an entry, it checks whether the
entry's document is a match, and skips it if not. The check runs before
Pass 1 picks its candidates, so a non-matching document can never take a
candidate's place. This makes it a **pre-filter**: it filters what is ranked,
not what is returned.

### Where inline filtering falls short

Take a predicate that matches 3,000 documents in the example store, 3% of it,
scattered at random. The search reads a quarter of the store, so it finds
about a quarter of the matches: **about 770**. Pass 2 is meant to rank 1,000
candidates, and gets 770. A predicate matching 1,200 documents fares worse:
the search finds about 300 of them. The other 900 are never looked at,
however close they are to the query.

The results still look complete. A caller asking for 100 gets 100, drawn from
a third of the matches, and nothing in the response says so.

It gets worse when a request lowers `max_probes` for speed. At 16 probes the
search reads 1,600 entries and finds about 48 of the 3,000 matches. Now even
the results are short: 48 where 100 were asked for.

There is a second problem, which is cost. The search reads the same 25,600
entries whatever the predicate, and checks each one only after reading it. A
predicate that matches 3% of the store costs as much I/O as no predicate at
all.

## Three ways to filter, and what must not change

Every filtered vector search, in minnal or elsewhere, uses one of three
strategies or a mix of them:

- **Pre-filtering, exact.** Take the matches and score every one, with no
  index. The answer is exact, and the cost grows with the number of matches,
  so this suits a predicate that matches few documents. It is minnal's exact
  path.
- **Inline filtering.** Search the index, skipping non-matches as they are
  read. It is cheap when matches are common, because the nearest postings
  already hold plenty of them. It is what minnal does for larger predicates.
- **Post-filtering.** Run the unfiltered search and drop the results that do
  not match. It is the cheapest, and it returns too few results as soon as
  the predicate rejects many of the top ones. minnal does not do this.

No one strategy is best: which wins depends on how many matches there are and
where they lie. The design keeps four things fixed while choosing between
them:

- **The filter stays a pre-filter.** It is applied before candidates are
  chosen, never to the results (user constraint, 2026-11-28).
- **The final ranking stays Pass 2's**, from whole-document codes.
- **An unfiltered search that already finds enough candidates costs no
  more** than it does now.
- **A search that cannot find enough says so**, the way `degraded_fields`
  already reports an incomplete field index.

## Part 1. The exact path (built)

When the predicate matches at most `first_pass_top_k` documents, Pass 1 has
nothing to do. It exists to cut the store down to 1,000 candidates, and here
there are 1,000 or fewer matches to begin with. So the search skips the
postings and scores every match directly (`service/exact.rs`):

1. It turns the matches into a sorted list of document keys
   (`Database::matching_keys`). When at most 10,000 documents match, the field
   index already holds their keys, and since `first_pass_top_k` is at most
   10,000, that is always the case here.
2. It reads the matches' whole-document codes by key, 2,048 at a time. A code
   is about 800 bytes at 768 dimensions, so a batch is about 1.6 MB.
3. It scores each batch with Pass 2's estimator and keeps the best `top_k`
   (`service/pass2.rs`, which Pass 2 also scores through). It holds a scoring
   permit only while scoring a batch, never while reading the next one.

A match with no whole-document code is skipped: it has not been embedded yet,
or has no text, so the indexed search would not find it either.

**The answer is exact.** Every match is scored by the same estimator that
ranks the final results, so the result is the true top `top_k` of the matches.
It can never be worse than the indexed search, which can only miss documents.

**It is cheap.** Each match costs one read by key and one score. On
`musics_200k`, Pass 2 reads and scores 1,000 candidates in 1.0 to 1.5 ms, so
the exact path costs roughly 1.5 µs a match. For the example store, a
predicate matching 500 documents costs about 0.75 ms. An inline search would
have read 25,600 entries, about 2.6 ms, and found only about 128 of the 500.

**It needs no routing epoch.** Whole-document codes do not depend on the
postings, so a split or a rebuild running at the same time cannot change what
the exact path reads.

## Part 2. The adaptive probe: read until the pool is full (built)

### The idea

Return to the predicate matching 3,000 documents. After reading 256 postings,
the search has found 770 matches. It wants 1,000. A fixed probe stops there.

The adaptive probe keeps going. It has just learned something useful: in what
it has read, about **3 entries in every 100 were matches**. To find the 230 it
still lacks, it needs about 7,700 more entries, roughly 77 more postings. So it
reads the next-nearest postings, scores them the same way, and checks again.

Each round of reading is a **wave**. The first wave is the 256 postings a
fixed probe reads, so a predicate whose matches are plentiful costs exactly
what a fixed probe costs. Later waves happen only when the first wave came up short.

Three numbers drive it, all defined by the example:

- the **target**, `T`: the number of matching documents wanted, 1,000 here;
- the **found count**, `m`: matching documents found so far, 770 after wave 1;
- the **match rate**, `r`: matches found per entry read, 770 / 25,600, about
  0.03.

### The target

The search widens until it has `first_pass_top_k` matching documents, the
same number of candidates an unfiltered search hands to Pass 2. The filtered
search honours the existing setting rather than adding a new one.

A document can have entries in several postings, so `m` counts distinct
documents, keeping each one's best chunk score across waves. And `m` can
reach `T` only if there are more than `T` matches. A predicate with fewer
takes the exact path, which Part 1 already handles.

### When to stop

After each wave the search stops if any of these holds:

- **It has enough:** `m` has reached `T`.
- **It has hit the ceiling:** it has read `probe_ceiling` postings (default
  4,096, the largest `max_probes` allowed).
- **It has read every posting.**

Then Pass 1 keeps `T` of the documents it found and Pass 2 runs as usual.
It keeps first every document a fixed probe would have found, those with an
entry in the `max_probes` nearest postings, and fills the rest of the `T`
with the best of the others by Pass 1's score.

That order matters because Pass 1's score is a coarse estimate. Ranked by it
alone, a document from a later wave can push out one from the nearest
postings, and a fixed probe, which never cuts when it finds fewer than `T`,
would have handed that document to Pass 2. A search reads past the nearest
postings only when they hold fewer than `T` documents, so all of them always
fit. Pass 2's pool under `adaptive` therefore holds every document of
`fixed`'s, and since Pass 2 scores a document the same however it was found,
`adaptive`'s results are at least as good as `fixed`'s at every rank, by
Pass 2's score.

The order changes only which documents are kept. When the waves stop is
decided by every document found, as listed above, and Pass 2 never gets more
than `T`.

The search never needs to stop because it has found every match. A predicate
reaches the inline search only when it matches more than `T` documents, so
`m` reaches `T` before it could reach `|M|`.

### How big the next wave is

The match rate gives the estimate: `(T − m) / r` more entries. In the example,
230 / 0.03 is about 7,700 entries. The search adds the next-nearest postings
until their entry counts reach that number. It knows each posting's entry
count without reading it: the counts are kept in memory (the `CountTable`).

An estimate from one wave can be wrong. Postings further from the query may
hold fewer matches than nearer ones, so the next wave may find less than
promised. Two rules keep this from dragging on:

- **A little headroom.** The search asks for a quarter more than the estimate.
- **The total grows by at least half each wave.** A wave is never smaller
  than half of everything read so far. So even if every estimate falls short,
  the search goes from 256 postings to the ceiling of 4,096 in at most seven
  waves.

In the example, the estimate with headroom is about 97 postings, and half of
what was read is 128, so wave 2 reads 128 postings. At 3 matches per 100
entries they hold about 384 matches, bringing `m` to about 1,150. The search
stops after 384 postings, having read half again as much as a fixed probe, and
Pass 2 ranks a full pool of 1,000.

If no wave has found a match yet, there is no rate to estimate from. The next
wave is then half of everything read so far, the least any wave reads, so the
search keeps growing by half until it finds matches or reaches the ceiling.

### Why measure the rate instead of assuming it

The search could size every wave from the store-wide rate. It does not,
because a predicate's matches are rarely spread evenly around a given query.
Three predicates, each matching 3,000 documents of a store of financial
texts, show why:

- **`tenant_id = 42`** has nothing to do with the topic. Its matches are
  scattered, the measured rate matches the store-wide 3%, and either estimate
  works.
- **`category = 'finance'`**, searched with a finance query, has its matches
  crowded near the query. Wave 1 might find 1,400 of them and stop at once.
  The store-wide rate would have predicted 770.
- **`category = 'sports'`**, searched with a finance query, has its matches
  far from it. Wave 1 might find 50. The store-wide rate would have predicted
  770 and sized wave 2 far too small. The measured rate shows the truth: this
  search would need to read nearly the whole store. Part 3 shows how the
  search notices that and switches to the exact path.

AlloyDB gives the same reason for its adaptive filtering: statistics gathered
ahead of time "aren't always accurate". The rate a search sees in its own
postings is.

### Without a predicate

An unfiltered search can come up short too, for a different reason. Probing
counts postings, but Pass 1 counts documents, and a posting holds one entry
per document with chunks in it. How many documents 256 postings hold depends
on how many chunks each document puts in a posting.

The example store's documents are short, one entry each, so a posting holds
100 documents and 256 postings hold 25,600: far more than 1,000.

Now take a store of 20,000 long documents of about 40 chunks each. A
document's chunks are close in meaning, so they tend to be filed together. A
posting of 128 chunks then holds about three documents, and 256 postings hold
about 800. Pass 2 ranks 800 candidates where the store's settings ask for
1,000, and nothing says so. A request that lowers `max_probes` can do the same
on any store.

The adaptive probe handles this with the same machinery, with "every
document" in place of "every match":

1. **The target** is still `first_pass_top_k` documents.
2. **Wave 1 is sized before anything is read.** An entry is one document in
   one posting, so a set of postings holds at most as many documents as it
   has entries, and the entry counts are in memory. Wave 1 takes the 256
   nearest postings, then keeps adding postings until their entries reach
   1,000. In the long-document store that is about 330 postings. In the
   example store, and on FiQA and `musics_200k` at the default settings, it is
   exactly the 256 a fixed probe reads.
3. **A later wave is needed only when documents repeat.** A document with
   entries in several of the postings read counts once, so the documents
   found can fall short of the entries read. The next wave is sized from the
   measured rate, as above.
4. **It stops** at the target, at the ceiling, or when every posting has been
   read. It cannot stop at "every document found", because the store keeps no
   count of the documents it has indexed. A store with fewer than 1,000
   documents therefore reads every posting, which in such a small store is
   not many.

When wave 1 is enough, the adaptive probe reads nothing extra. It only adds
up entry counts held in memory and counts the documents Pass 1 already groups.

A full pool does not by itself mean a better ranking: the documents a wider
probe adds are further from the query. Whether it pays off on unfiltered
searches is measured (*How it is judged*), and a store can turn it off.

### Choosing the probe strategy per store

Whether a search may widen is a store setting, `probe_strategy`, kept in the
schema's `vector_index.search` beside `max_probes`:

- **`adaptive`** (the default) reads wave 1 and widens until it has
  `T` candidates, up to `probe_ceiling` postings.
- **`fixed`** reads the `max_probes` nearest postings and stops. A
  query's cost is bounded by `max_probes`, and a short pool is reported but
  not repaired.

One setting governs filtered and unfiltered searches alike, so a store has a
single rule for how far a search may read. Like the other search settings it
changes no stored data, so it can be changed at any time, and a request can
override it. `probe_ceiling` sits beside it and must be at least
`max_probes`.

`adaptive` is the default because it costs nothing where wave 1
already finds enough, as it does for every unfiltered search on FiQA and
`musics_200k` at the default settings. A store then gets a full pool
when it needs one, without tuning.

### What the response reports

Every search response gains a `probe` object, so a caller can see how far the
search read and whether it found enough:

| Field | Meaning |
|---|---|
| `strategy` | `fixed` or `adaptive`, as resolved for this request |
| `postings_read` | postings read |
| `entries_read` | entries those postings held |
| `waves` | waves read: 1 when the nearest `max_probes` postings were enough |
| `candidates` | documents Pass 1 found; with a predicate, matching ones |
| `complete` | `false` when the search stopped short of `T` candidates while unread postings could hold more |

The exact path reads no posting, so its `probe` is `null` when the search
takes it from the start; after a hand-over, `probe` shows what the inline
search read first. A filtered search's response also has a `filter` object:

| Field | Meaning |
|---|---|
| `strategy` | `exact`, `inline`, or `inline_then_exact` when an inline search handed over to the exact path (Part 3) |
| `matches` | `\|M\|`, from the field index |

`complete: false` means Pass 2 ranked a short pool. The results themselves
are short only when `candidates` is below `top_k` too.

### Waves, the scoring gate and the routing epoch

Each wave is a separate read of the store, and a read is an `.await`. A
search must never hold a scoring permit across an `.await`, so it gives its
permit back after scoring each wave and takes one again for the next.

The search holds the routing epoch across all its waves, because every wave
must see the same set of postings. A split waits to publish until the
searches that entered the epoch before it finish, so a widening search delays
a split by its own length. That is bounded by the ceiling and, with a
predicate, by Part 3's switch to the exact path. Other searches and writes do
not wait, because entering the epoch never blocks.

### Measured

The frozen eval compares the two strategies on one index
(`MINNAL_BENCH_ADAPTIVE=1`, `eval/frozen_eval/adaptive.rs`; commit 2caf777,
gemma embeddings, 1-bit Pass-1 codes, `first_pass_top_k` 1,000, ceiling
4,096). Each setting runs every judged BEIR test query once with a fixed
probe and once with an adaptive one. SciFact has 5,183 documents in 138
postings; FiQA has 57,600 in 981.

The filtered rows use a predicate keeping every `k`-th document by row
number. That has nothing to do with topic, so the matches are spread evenly
over the postings: the `tenant_id` case above. A filtered row is judged
against the relevant documents the predicate keeps, and a query with none is
left out. The *exact* row scores every match, which no index search can beat,
and shows how far each probe falls short of it. Every predicate here matches
more than 1,000 documents, so Part 1's rule alone sends it to the index;
these rows are the index search, which Part 3's planner may or may not pick.

nDCG is given at @10 / @20 / @30 / @40 / @50 / @100.

**Without a predicate**, adaptive changes nothing once the nearest postings
hold 1,000 documents. On FiQA that is from `max_probes` 16 up, including the
default 256, where both read the same postings and score the same in the same
time (3.9 ms median). Below that, the fixed probe hands Pass 2 a short pool
and adaptive fills it:

| Store, `max_probes` | Fixed | Adaptive | Postings read |
|---|---|---|---|
| SciFact, 4 | 0.695 / 0.701 / 0.703 / 0.706 / 0.706 / 0.707 | 0.765 / 0.770 / 0.771 / 0.774 / 0.775 / 0.776 | 4 → 20.6 |
| SciFact, 8 | 0.727 / 0.732 / 0.734 / 0.736 / 0.738 / 0.739 | 0.765 / 0.770 / 0.771 / 0.774 / 0.775 / 0.776 | 8 → 20.6 |
| SciFact, 16 | 0.753 / 0.758 / 0.759 / 0.761 / 0.763 / 0.764 | 0.757 / 0.761 / 0.763 / 0.765 / 0.766 / 0.767 | 16 → 19.5 |
| FiQA, 4 | 0.392 / 0.414 / 0.421 / 0.426 / 0.430 / 0.439 | 0.441 / 0.464 / 0.475 / 0.481 / 0.484 / 0.497 | 4 → 13.1 |
| FiQA, 8 | 0.425 / 0.447 / 0.458 / 0.463 / 0.466 / 0.478 | 0.440 / 0.463 / 0.474 / 0.480 / 0.483 / 0.496 | 8 → 12.9 |

SciFact at 32 and 64, and FiQA at 16, 32, 64 and 256, are identical under both.

**With a predicate**, a fixed probe falls short whenever the nearest postings
hold fewer than 1,000 matches, and adaptive reads on until they do:

| Store, matches, `max_probes` | Exact | Fixed | Adaptive | Postings read |
|---|---|---|---|---|
| SciFact, 2,592, 16 | 0.825 / 0.827 / 0.827 / 0.829 / 0.829 / 0.834 | 0.782 / 0.783 / 0.783 / 0.783 / 0.783 / 0.787 | 0.818 / 0.819 / 0.819 / 0.821 / 0.822 / 0.826 | 16 → 39.9 |
| FiQA, 28,800, 16 | 0.512 / 0.537 / 0.546 / 0.552 / 0.557 / 0.568 | 0.486 / 0.509 / 0.516 / 0.521 / 0.526 / 0.536 | 0.495 / 0.519 / 0.526 / 0.532 / 0.537 / 0.547 | 16 → 24.5 |
| FiQA, 5,760, 16 | 0.628 / 0.643 / 0.651 / 0.657 / 0.661 / 0.666 | 0.596 / 0.613 / 0.621 / 0.624 / 0.625 / 0.627 | 0.624 / 0.639 / 0.648 / 0.653 / 0.657 / 0.663 | 16 → 145.9 |
| FiQA, 5,760, 64 | (as above) | 0.623 / 0.637 / 0.644 / 0.653 / 0.654 / 0.658 | 0.624 / 0.640 / 0.647 / 0.652 / 0.656 / 0.662 | 64 → 135.0 |
| FiQA, 1,440, 16 | 0.802 / 0.807 / 0.811 / 0.811 / 0.811 / 0.815 | 0.756 / 0.762 / 0.762 / 0.762 / 0.762 / 0.762 | 0.792 / 0.797 / 0.802 / 0.802 / 0.802 / 0.805 | 16 → 662 |
| FiQA, 1,440, 64 | (as above) | 0.786 / 0.797 / 0.797 / 0.797 / 0.797 / 0.801 | 0.792 / 0.797 / 0.802 / 0.802 / 0.802 / 0.805 | 64 → 701 |
| FiQA, 1,440, 256 | (as above) | 0.792 / 0.802 / 0.802 / 0.802 / 0.802 / 0.806 | 0.792 / 0.797 / 0.802 / 0.802 / 0.802 / 0.805 | 256 → 677 |

Where the fixed probe already found 1,000 matches (FiQA's 28,800 at 64 and
256 postings, its 5,760 at 256), the two are identical and are left out. The
query counts are those with a relevant match: 152 on SciFact; 478, 143 and 46
on FiQA.

Three things stand out:

- **Adaptive closes most of the gap to the exact ranking at a small
  `max_probes`.** At 16 postings it recovers 85% of the gap on SciFact's half,
  and 88% of it on FiQA's tenth.
- **It never loses at @10, and elsewhere loses little.** The largest loss
  is FiQA's 1,440 matches at 256 postings: 0.005 at @20 to @50, on 46
  queries. A fixed probe there found 515 matches and Pass 2 ranked all of
  them; adaptive found 1,146, and its Pass 2 pool holds all 515 (the cut
  keeps them first). Recall@100 is the same for both, so no relevant match
  was lost: documents from the further postings that Pass 2 scores higher
  pushed a relevant one down, from the top 20 to below it. A larger pool can
  do that, whatever the cut. The only other loss is 0.001 at @40 for FiQA's
  5,760 matches at 64 postings.
- **A rare predicate makes it read most of the store.** For 1,440 matches,
  2.5% of FiQA, adaptive read about 680 of 981 postings, which took about
  5.2 ms at the median. The exact path scores those 1,440 matches in 1.0 ms
  and returns the exact ranking, so for this predicate reading on is the
  wrong choice. Part 3's planner makes that choice (its *Measured*, below,
  has the exact path's cost for every predicate).

## Part 3. The planner: exact or inline? (built)

### Why the rule from Part 1 is not enough

Part 1 sends a predicate to the exact path when it matches at most 1,000
documents. That rule is safe, but it gives up too early.

Take a predicate matching 1,200 documents, spread evenly over the example
store. It is above the rule, so it runs inline. To find 1,000 matches at 1.2
per 100 entries, an adaptive search must read about 83,000 entries, most of
the store, which takes about 5.6 ms. The exact path would score the 1,200
matches in about 0.9 ms and return the exact answer.

The planner makes this choice by comparing what the two paths would cost.

### The cost model

The exact path's work is the same for every match: read its whole-document
code by key, and score it. So its cost is a small fixed time plus a time per
match.

The inline path's work has three parts. Pass 1 reads entries, at a time per
entry. Pass 2 then reads and scores up to `T` candidates, which is the same
work the exact path does for as many matches. And each search pays a fixed
time to rank the postings and start each wave's reads.

The constants were fitted to the frozen eval's FiQA sweep, single client
(*Measured*, below), and are kept in `service/filter_plan.rs`. They are not
settings:

| Constant | Value | What it is |
|---|---:|---|
| `EXACT_NS_PER_MATCH` | 580 ns | reading and scoring one whole-document code (also Pass 2's cost per candidate) |
| `EXACT_CHUNKS_NS_PER_MATCH` | 1,550 ns | reading and scoring one match's chunks, only with a `chunk_weight` |
| `EXACT_FIXED_NS` | 0.22 ms | the exact path's time whatever the matches |
| `INLINE_NS_PER_ENTRY` | 50 ns | Pass 1's time per entry read |
| `INLINE_FIXED_NS` | 0.83 ms | ranking postings and starting the reads |

How many entries the inline path reads depends on where the matches are,
which the planner does not know. It assumes they are spread evenly. Then a
search must read about `T × E ÷ |M|` entries to find `T` matches, where `E` is
the store's total entry count. It never reads less than its first wave,
`max_probes` postings of average size, and a fixed probe reads exactly that.

So for a predicate with `|M|` matches:

- exact costs `0.22 ms + 580 ns × |M|`;
- inline costs `0.83 ms + 50 ns × max(first wave, T × E ÷ |M|) + 580 ns × T`.

The search setting `chunk_weight` changes the first of these. Above 0, the
final score also counts each document's best chunk. The inline path has scored
the chunks by then, but the exact path must read them, so each match costs it
580 + 1,550 ns. The chunk part grows with the number of chunks: it was fitted
on FiQA, with 3 per document, and measured 2,200 ns on profiles with 9.5
(`best-chunk-ranking-study.md`). The examples below are at the default weight,
0.

The planner picks the cheaper, after one rule that needs no model: with
`|M| ≤ T` it always takes the exact path, as Part 1 already does.

### Working it through

For the example store (`E` = 100,000, `T` = 1,000, a first wave of 25,600
entries):

| Matches | Exact | Inline | Planner picks |
|---:|---:|---:|---|
| 500 | 0.5 ms | — | exact (`\|M\| ≤ T`) |
| 1,200 | 0.9 ms | 5.6 ms (reads 83,000 entries) | exact |
| 3,000 | 2.0 ms | 3.1 ms (reads 33,000 entries) | exact |
| 5,000 | 3.1 ms | 2.7 ms (the first wave is enough) | inline |
| 30,000 | 17.6 ms | 2.7 ms | inline |

The exact path's cost grows with the matches. The inline path's falls as the
matches grow, until its first wave alone holds enough, and then stays flat.
So there is one crossover, here at about 4,300 matches, 4.3% of the store.

Where the crossover falls depends on the store's size:

| Store | Entries `E` | Exact path below about | As a share of documents |
|---|---:|---:|---:|
| Example store | 100,000 | 4,300 | 4.3% |
| FiQA (57,600 documents, 981 postings) | 112,898 | 4,600 | 8% |
| 1M documents, 3 entries each, 25,000 postings | 3,000,000 | 17,000 | 1.7% |

In a small store the first wave covers a large share of the entries, so the
crossover is where the exact path's cost meets that wave's. In a large store
the first wave covers a small share, and the crossover is where the two
costs meet while the inline search is still reading on. It then grows with
the square root of the store's size, `sqrt(T × E × 50 ÷ 580)`. A large store
sends a smaller share of predicates to the exact path, but more documents. A
tenant filter on a store with many tenants matches few documents per tenant,
and takes the exact path.

### Changing its mind mid-search

The inline estimate assumes the matches are spread evenly. Part 2's
`category = 'sports'` predicate breaks that: its matches sit together, in the
part of the index where sports documents are filed. Say it matches 6,000
documents. The planner expects the inline path's flat 2.7 ms against the exact
path's 3.7 ms, and chooses inline. But the query is about rowing, filed
elsewhere, and wave 1 finds only 50 matches.

Between waves the search redoes the estimate, with the rate it measured
instead of the assumed one (`exact_is_cheaper`). Here the rate is 50 in
25,600 entries, so the 950 matches still missing would take about 486,000
more entries, about 24 ms, more than the store holds. Scoring all 6,000
matches takes 3.7 ms. So the search stops reading, before Pass 2, and runs
the exact path. The response reports `inline_then_exact`, and its `probe`
shows what the search read before it handed over.

What was read is spent either way, so the comparison counts only what is
still to come: the entries still to read and Pass 2, against the whole exact
path. A first wave that finds no match at all gives no rate, and the matches
may lie anywhere, so the search hands over at once.

The search does not reuse what it read, because the exact path scores every
match anyway. The waste is bounded by what was read before the switch, which
is the first wave plus at most the waves whose estimates still favoured
inline. Here it spent about 2.1 ms on wave 1, so 5.8 ms in all against the
3.7 ms of choosing exact at the start. AlloyDB switches the same way, from
inline filtering to pre-filtering, when a filter turns out more selective
than its statistics said.

### Under the `fixed` strategy

A store with `probe_strategy: fixed` never widens, so its inline cost is its
first wave's alone, 2.7 ms in the example, whatever the predicate, and it has
no later wave at which to hand over. The planner still sends predicates with
`|M| ≤ T` to the exact path, and above that compares the exact path with that
fixed cost. So a rare predicate above `T` can run inline and come up short,
and the response says so with `complete: false`. That is the trade a store
makes by choosing `fixed`: a bounded cost per query rather than a full pool.

### The setting and its overrides

`filter_strategy` is a search setting like `probe_strategy`: in each store's
`vector_index.search`, with a config default, and overridable per request.
`auto` (the default) plans as above. `exact` always scores every match, and
`inline` always reads the index; neither hands over. They serve evaluation,
comparing the two on a real query, and are a way out, per store or per
request, if the cost model misjudges a workload. `inline` with
`probe_strategy: fixed` reproduces the inline search of a fixed probe
exactly.

### Measured

The frozen eval runs the planner on the same index and queries as Part 2's
*Measured* (`MINNAL_BENCH_ADAPTIVE=1`, `eval/frozen_eval/adaptive.rs`; gemma,
one client, the commit that built Part 3). Its `auto` rows take the doc
store's steps: the planner's path, the inline search with its hand-over, and
the exact path after a hand-over. They are compared with the exact path and
with the adaptive inline search, which is what Part 2 runs for every
predicate above 1,000 matches. The eval hands the exact path the matches'
keys directly; the doc store also turns the field index's rows into keys,
which this does not time.

There are two kinds of predicate. *Spread* predicates keep every 2nd, 5th,
10th, 20th or 40th document by row, unrelated to topic, so the matches are
spread as the cost model assumes. *Topic* predicates give each document one
of 40 topics (the nearest of 40 evenly spaced documents' embeddings) and keep
one or two topics, so the matches sit together. A query is judged only if
the predicate keeps one of its relevant documents, so the judged queries are
on the predicate's topic, near its matches.

**At the default settings** (`max_probes` 256), on FiQA, median latency:

| Matches | Kind | `auto` takes | Exact | Inline (adaptive) | `auto` |
|---:|---|---|---:|---:|---:|
| 28,800 | spread | inline | 17.6 ms | 3.2 ms | 3.3 ms |
| 11,520 | spread | inline | 7.3 ms | 2.8 ms | 2.8 ms |
| 10,816 | topic | inline | 6.9 ms | 3.1 ms | 3.1 ms |
| 6,674 | topic | inline | 4.4 ms | 2.6 ms | 2.7 ms |
| 5,760 | spread | inline | 3.6 ms | 2.5 ms | 2.6 ms |
| 3,775 | topic | exact | 2.4 ms | 2.8 ms | 2.7 ms |
| 2,880 | spread | exact | 2.0 ms | 2.7 ms | 2.0 ms |
| 1,440 | spread | exact | 1.0 ms | 5.2 ms | 1.0 ms |

The model put the crossover at about 4,600 matches. Measured, it lies between
3,775 (exact faster) and 5,760 (inline faster), and `auto` took the faster
path for every predicate. The 3,775-match row has only 10 judged queries;
over all 648 queries the exact path and `auto` both take 2.4 ms.

Where `auto` takes the inline path it runs the same search, so its nDCG is
the inline search's. Where it takes the exact path, nDCG becomes the exact
ranking's, at @10 / @20 / @30 / @40 / @50 / @100:

| Matches | Inline (adaptive) | `auto` (exact) |
|---:|---|---|
| 2,880 | 0.724 / 0.736 / 0.736 / 0.745 / 0.747 / 0.747 | 0.728 / 0.740 / 0.740 / 0.750 / 0.750 / 0.751 |
| 1,440 | 0.792 / 0.797 / 0.802 / 0.802 / 0.802 / 0.805 | 0.802 / 0.807 / 0.811 / 0.811 / 0.811 / 0.815 |
| 3,775 (topic) | 0.717 / 0.717 / 0.717 / 0.717 / 0.728 / 0.761 | 0.717 / 0.717 / 0.717 / 0.717 / 0.717 / 0.760 |

On the spread predicates the exact ranking is better at every cutoff. On the
topic predicate, with 10 queries, it is equal to @40 and 0.011 lower at @50:
the exact path ranks every match by Pass 2's estimate, so an irrelevant match
the index search never found can rank above a relevant one.

**At `max_probes` 16**, a store tuned for speed, the first wave is small and
the adaptive search reads on much further for a rare predicate, so the exact
path's lead is larger: for 1,440 matches the adaptive search read 662
postings in 5.1 ms, `auto` took 1.0 ms; for 2,880, 3.5 ms against 2.0 ms. On
SciFact (5,183 documents) a predicate keeping half the store, 2,592 matches,
ran inline under `auto`, 1.5 ms against the exact path's 1.7 ms.

**The hand-over** needs a query that finds the matches sparser than the even
spread the planner assumed. The judged queries never do, because they sit
on the predicate's topic. So the topic predicates were also run for every
query, on any topic, timed but not judged:

| Matches | `max_probes` | Adaptive inline, p50 / p95 | `auto`, p50 / p95 | Handed over |
|---:|---:|---|---|---:|
| 10,816 | 16 | 2.0 / 4.2 ms | 2.0 / 4.1 ms | 2 of 648 |
| 6,674 | 16 | 2.4 / 6.0 ms | 2.4 / 5.0 ms | 30 of 648 |
| 6,674 | 64 | 2.3 / 4.2 ms | 2.3 / 4.4 ms | 3 of 648 |
| 6,674 | 256 | 2.7 / 3.0 ms | 2.6 / 2.9 ms | 0 of 648 |
| 3,775 | 256 | 4.3 / 7.1 ms | 2.4 / 2.6 ms (exact) | — |

The hand-over fires for the off-topic queries of a predicate just above the
crossover, at a small `max_probes`, and trims the slow tail: at 6,674 matches
and 16 postings, p95 went from 6.0 to 5.0 ms. At the default 256 postings the
first wave already holds enough matches, and it never fires. Most of the
planner's gain comes from choosing the exact path at the start: for the
3,775-match topic over every query, the adaptive search read 567 postings,
4.3 ms at the median and 7.1 ms at p95, where the exact path took 2.4 and
2.6 ms.

Not measured yet: latency under concurrent searches, the row-to-key
conversion the doc store adds to the exact path, and qwen embeddings.

## Part 4. A cheaper inline check (measured; the batched check is built)

Parts 2 and 3 decide how much an inline search reads. This part looks at what
each entry it reads costs. Three steps make up that cost, per posting:

1. **Find the keys.** The store reads the posting's keys from its key index.
   A key is the posting's id followed by a document's id, and points at the
   entry's code in the value log.
2. **Read the codes.** Every entry's code is read from the value log. Codes
   lying within 512 bytes of each other are read with one disk read.
3. **Check, then score.** Each entry's document is tested against the
   predicate. A non-match is skipped; a match has its chunks scored.

Part 3's fit puts the three together at about 50 ns per entry, so at the
default 256 postings on FiQA, about 31,600 entries, they make up about
1.6 ms of a filtered search's 2.5 to 3.3 ms. Part 4 had two ideas for
shrinking it: skip reading a non-match's code (4a), and make the check itself
cheaper (4b).

### What the steps cost

The frozen eval measures each step on FiQA (`MINNAL_BENCH_INLINE_COST=1`,
`eval/frozen_eval/inline_cost.rs`; gemma, 1-bit codes, one client, tmpfs).
For every query it scans the postings a fixed probe reads twice, once for the
keys alone and once for keys and codes, and the difference is the code reads.
It then checks the scanned documents against four tests, the way Pass 1
does:

- **free**: a lookup in a list of booleans, the floor;
- **key set**: a hash set of the matching keys, which is what a predicate
  matching at most 10,000 documents becomes;
- **row map**: what a broader predicate becomes in a store keyed by `str`,
  `uuid` or `u128`. A field index does not record documents by key but by
  row id, a small number each document is given in the order it was first
  written, and the store's row map turns a key into its row id. The check
  looks the entry's key up in the row map, under the map's read lock, and
  tests the row id against the predicate's bitmap. (A `u64` store computes
  the row id from the key, with no lookup.) Predicates keeping 20% and 60% of
  the documents are built on a namespace of their own over the eval's keys.

At 256 postings, per query at the median:

| Step | Time |
|---|--:|
| Keys alone | 0.85 ms |
| Keys and codes | 1.48 ms |
| Codes alone (the difference) | 0.63 ms, about 20 ns per entry |

Per entry, the check costs:

| Test | One thread | Thread pool, a lock per entry | Thread pool, a lock per 1,024 entries |
|---|--:|--:|--:|
| free | 1.3 ns | 1.2 ns | 1.8 ns |
| key set, 10% | 15 ns | 4.3 ns | 2.6 ns |
| row map, 20% | 29 ns | 28 ns | 2.8 ns |
| row map, 60% | 18 ns | 28 ns | 2.7 ns |

The row map's check was no faster on the thread pool than on one thread.
Pass 1 scores entries on every thread of the pool at once, and each check
took the row map's read lock on its own. Taking even a read lock writes to a
counter inside the lock, and with every thread writing to that one counter,
the threads waited on each other for it. In a whole search at 256 postings,
the 60% row-map predicate added 0.61 ms to a 3.64 ms search, 17%.

### 4b. The check: one lock per batch (built)

Pass 1 splits its scoring into tasks of 4,096 entries (for 1-bit codes; the
task floor, divided by the code width). Each task takes its entries 128 at a
time, in three steps:

1. It collects the document keys of the batch's entries.
2. It checks them all with one call (`RowFilter::contains_each`, reached
   through the `DocFilter` trait in `service/doc_filter.rs`). For the row
   map, that call takes the read lock once, looks up all 128 keys, and
   releases it.
3. It scores the entries that passed.

Measured with batches of 1,024 entries, the check costs 2.7 ns per entry on
the pool, about what the key set costs, and the 60% row-map predicate adds
0.10 ms to a whole search at 256 postings, where a lock per entry added
0.61 ms. With batches of 128, a whole search with the 60% row-map predicate
is within 0.1 ms of one with the free test at both 64 and 256 postings. The
results are the same either way: a batch checks each document exactly as a
single check does.

Holding the lock for a whole batch has a cost outside the search: writes to
the store wait for it. Section 4c measures that wait, and why a batch is 128
entries.

The check sits inside the scoring task, not in a pass of its own before
scoring: such a pass walks the entries a second time, and measured, that
walk alone cost about 0.2 ms at 256 postings.

Batching is the filter's choice (`DocFilter::batched`), and only the row
filter batches. Any `Fn(&[u8]) -> bool` is still a `DocFilter`: it takes no
lock, so it is checked entry by entry as Pass 1 scores, as before.

The second idea for the check was to check lazily: score every entry first,
then check documents in score order until `first_pass_top_k` have passed.
At 60% that would be about 1,700 checks instead of 25,600. With the batched
check, all 31,600 checks of a search at 256 postings cost about 0.09 ms, so
lazy checks have almost nothing left to save. They would also move the check
after scoring, which the pre-filter rule (checked per entry, before scoring)
does not allow. They are not built.

### 4c. What the batched check costs writes (measured; 128 entries per hold built)

The row map is shared by searches and writes. A filtered search only reads
it, but every put to an indexed `str`, `uuid` or `u128` store resolves its
key's row id under the map's **write** lock, whether the key is new or not
(`KVStore::resolve_row_id_alloc`). The lock is needed because a write can
change the map under a reader: it can add a slot, grow the key bytes into a
new mapping, or double the slot table, and the last two unmap memory a
reader may still be reading.

A write cannot take the write lock while any search holds the read lock, so
it waits for every batch check in progress. The lock is fair: once a write
is waiting, a search that asks for the read lock waits behind it. A write
therefore never waits for checks that start after it, only for those
already running. How long those take is the question, and it is not 1,024
times the cost of one lookup. On a busy pool, the thread holding the lock
shares its core and caches with scoring, and it can be descheduled while it
holds the lock.

**How it was measured.** The frozen eval measures it on FiQA
(`MINNAL_BENCH_ROW_MAP_WAIT=1`, `eval/frozen_eval/row_map_wait.rs`; 57,600
documents, a 32-core host, tmpfs, commit `b86b9bc`, one run of 5 s per
setting):

- Four writer threads each resolve an existing document's row id and then
  pause 250 µs, about 13,000 writes a second in all. Each resolve is timed
  whole: the wait for the lock plus one lookup, about 0.4 µs.
- 1, 4 or 16 search threads run fixed-probe searches at 256 postings back to
  back, with a predicate keeping 60% of the documents. Past four, searches
  queue at the scoring gate, so 16 keeps the pool fully busy.
- As a control, the same writers write to a second store whose row map no
  search reads. That shows the wait a busy machine causes by itself.

**The wait is the lock's.** With Pass 1's batches of 1,024 entries, a write
waits (µs):

| Searches running | p50 | p99 | p99.9 | Writes over 5 µs | p99, writes to another store |
|--:|--:|--:|--:|--:|--:|
| 0 | 0.4 | 1.1 | 1.6 | 0.01% | |
| 1 | 0.4 | 53 | 90 | 12% | 1.5 |
| 4 | 0.7 | 298 | 678 | 24% | 2.5 |
| 16 | 44 | 1,313 | 2,287 | 63% | 3.2 |

Writes to the other store wait no more than writes with no search running,
so the waits in the main columns come from the shared lock, not from a busy
CPU. A search's hold is longer than its lookups alone. With no writers, a
batch's hold is 28 µs at the median with one search and 55 µs with 16, and
its p99 is 62 µs and 207 µs. With writers, the hold's p99 rises to 93, 420
and 1,512 µs at 1, 4 and 16 searches. A search that asks for the lock while
a write is queued waits too, and that wait is timed as part of its hold.

**Smaller batches shorten the wait, up to a point.** The same runs with
each of Pass 1's batches of 1,024 entries checked in smaller batches inside
the eval's filter, one hold of the lock per batch (a batch of 1 is a lock
per entry):

| Entries per hold | Write p99 at 1 / 4 / 16 searches, µs | Write p50 at 16, µs | Searches a second at 16 | Search p50 at 1, ms |
|--:|--:|--:|--:|--:|
| 1,024 | 53 / 298 / 1,313 | 44 | 648 | 3.46 |
| 128 | 17 / 85 / 1,065 | 9.0 | 647 | 3.42 |
| 16 | 4.4 / 45 / 922 | 1.5 | 645 | 3.54 |
| 1 | 1.9 / 64 / 592 | 1.5 | 482 | 4.35 |

From 1,024 entries down to 16, the searches lose nothing measurable, and the
waits at one and four searches shrink: about threefold at 128, six- to
twelvefold at 16. A lock per entry costs
the searches a quarter of their throughput at 16 searches, and 0.9 ms of
median latency at one: the cost that made Part 4b batch the check. With
the pool fully busy, the p99 stays near a millisecond at every batch size,
a lock per entry included. There, some thread holds the read lock nearly all
the time, and only a lookup that takes no lock would remove that tail.

**128 entries per hold (built).** Pass 1 checks 128 entries per hold of the
lock (`CHECK_BATCH` in `service/pass1.rs`). It keeps most of what smaller
batches gain for writes, with holds an eighth as long as 1,024's. Measured
against 1,024 in alternating runs, two of each, with the settings above:

| | 1,024 per hold | 128 per hold (built) |
|---|--:|--:|
| Write p99, 1 / 4 / 16 searches | 52–54 / 273–286 / 1,289–1,355 µs | 18 / 76–79 / 1,074–1,080 µs |
| Write p50, 16 searches | 37–45 µs | 13 µs |
| Writes over 5 µs, 16 searches | 61–63% | 64% |
| A hold's p99 with no writers, 1 / 4 / 16 searches | 60–61 / 194–200 / 200–208 µs | 9 / 27–28 / 28 µs |
| Search p50 with no writers, 1 / 4 / 16 searches | 3.46–3.54 / 6.48–6.61 / 24.26–24.33 ms | 3.28–3.45 / 6.39–6.53 / 23.96–24.74 ms |
| Searches a second at 16, no writers | 658–661 | 648–665 |

At light load a write's tail wait shrinks three- to fourfold. With the pool
fully busy, the median wait shrinks threefold and the p99 by a fifth, but
most writes still wait a little, as they do at any batch size. The searches
are as fast as with 1,024.

**The batch must not decide the tasks.** Pass 1 splits its scoring into
tasks no smaller than the task floor, so that it wakes no more of the pool
than the work needs (`semantic_search/service/CLAUDE.md` → *Keep the task floors*).
Letting rayon split a list of 128-entry batches with that floor as its
minimum does not give the same tasks as a list of 1,024-entry batches:
rayon halves the list while each half stays at or above the minimum, so the
split depends on how many items the list has. Built that way, a lone
filtered search at 256 postings took 3.66–3.85 ms at the median against
3.34–3.36 ms with 1,024, though throughput under load was unchanged. So
Pass 1 cuts the entries into tasks of exactly the floor's size itself (8 at
256 postings) and each task loops over its batches. The split rayon chose
made writes wait less still (p99 55 µs at four searches, 830–847 µs at 16),
because fewer threads held the lock at once; the built split gives that up
to keep a lone search's latency.

**The writes cost the searches nothing measurable.** At 1,024 entries per
hold, a search's median latency is the same with and without the writers:
3.46 against 3.44 ms at one search, 6.76 against 6.60 at four, and 24.57
against 24.55 at 16. At 128 it is the same too, within 0.15 ms.

**Who pays.** Only writes to a store keyed by `str`, `uuid` or `u128` wait,
and only while that same store serves filtered searches whose predicate
matches more than 10,000 documents (a smaller one becomes a key set, which
takes no lock). The wait comes before the write takes its bucket lock, so
it delays that write alone, not the writes queued behind it. Against a
write's own cost, a WAL fsync of about 0.7 ms on this host's NVMe, the
median wait is negligible. The p99 of about 1.1 ms under a fully busy pool
is not.

**Not measured:**
- whole puts on a real disk;
- repeated runs of the batch-size sweep (each of its figures is from one
  run; the 1,024 and 128 runs, two each, agreed within about 10%);
- inserts of new keys, which also grow the map; past 70% full, an insert
  doubles the slot table under the write lock, and every search's checks
  wait for that.

**Not built: a row map read without a lock.** Only this removes the tail
under a fully busy pool. It needs three changes to the row map:

- reserve each mapping's address space once, so growing it never moves it;
- keep a replaced slot table alive until the readers that started before
  the swap have left;
- write each slot's id last, as an atomic store with release ordering.

That is a sizeable change to `field_index`, for a wait that only writes to
a store under heavy filtered-search load pay.

### 4a. The code reads: read only the matches' codes (measured, not built)

Pass 1 reads every entry's code before it checks the entry, so the code of
an entry the predicate rejects is read for nothing. The search could instead
read the posting's keys, check them, and then read only the matches' codes.

Two things could make that a poor trade:

- **Rare predicates rarely search inline.** The rejected share is large only
  for a rare predicate, and Part 3 sends a rare predicate to the exact path
  when that is cheaper. On FiQA a predicate searched inline matches more than
  about 4,600 documents, 8% of the store, so the most it rejects is about
  92%.
- **Skipping could break merged reads.** Codes are about 100 bytes, and codes
  within 512 bytes are read together. At 90% rejected, the kept codes lie
  about 1,000 bytes apart, and each becomes a read of its own: thousands of
  small reads in place of a few large ones.

Part 5 times the read on its own, as *matches only*: the keys, the check,
then the matches' codes, against today's read followed by the check. Timed
that way, at 256 postings, it saves 0.24 to 0.34 ms for predicates keeping a
tenth of FiQA or one or two topics.

That comparison favours matches only. In a real search the check is not a
step of its own: Pass 1 checks each batch of entries inside the task that
scores them (4b), where it adds almost nothing to the search's time. Matches
only cannot do that, since it must check every key before it reads any code,
so it adds a pass over the keys that today's search does not make. Part 4b
measured such a pass, walking the entries a second time, at about 0.2 ms.

So the saving has to be measured in whole searches. The frozen eval does
that with a prototype (`MINNAL_BENCH_WHOLE_SEARCH=1`,
`eval/frozen_eval/whole_search.rs`): a wrapper around the store whose
posting scan reads the keys, checks them as Pass 1 does, and reads only the
matches' codes. Every FiQA query searches each predicate that `auto` searches
inline, both ways, at 64 and at 256 postings. The probe is fixed, because the
adaptive probe sizes its next wave from the entries a scan returns, and the
prototype changes that count. With a fixed probe both ways read the same
postings, and they returned the same results in every search.

Each search is timed twice:

- **warm**, with all of the store's files in the page cache;
- **cold**, with the posting codes' value-log files dropped from the page
  cache just before the search, so the codes come from the disk (an NVMe
  drive) while the keys and Pass 2's codes stay cached. This models a store
  too large for memory whose key index still fits.

The table gives the mean of a whole search, in ms, from the call to its
results. *Today* is read through the prototype's wrapper with every code
read, and stays within about 0.1 ms of a search through the store itself. A
second run agreed with this one on every saving within 0.2 ms.

| Predicate | max_probes | Warm: today | Warm: matches only | Cold: today | Cold: matches only |
|---|--:|--:|--:|--:|--:|
| 1 in 2 | 64 | 1.97 | 2.07 | 7.27 | 7.33 |
| 1 in 2 | 256 | 3.50 | 3.92 | 6.59 | 7.12 |
| 1 in 10 | 64 | 1.47 | 1.38 | 6.66 | 4.70 |
| 1 in 10 | 256 | 2.97 | 2.90 | 6.34 | 7.96 |
| Two largest topics | 64 | 1.81 | 1.82 | 6.99 | 6.14 |
| Two largest topics | 256 | 3.22 | 3.42 | 6.54 | 7.52 |
| Largest topic | 64 | 1.59 | 1.52 | 6.78 | 5.11 |
| Largest topic | 256 | 3.04 | 3.10 | 6.35 | 7.77 |

What it shows:

- **Warm, matches only saves at most 0.1 ms**, under 7%. At the default 256
  postings it saves 0.07 ms at best and costs up to 0.2 ms for a topic. When
  half the documents match, it costs 0.1 to 0.4 ms: it pays for the extra
  pass over the keys and skips few reads, since the codes it keeps lie close
  enough together to be read in the same merged reads.
- **Cold, at 64 postings, it saves 0.9 to 2.0 ms** (12 to 29%) for the
  predicates keeping a tenth of the documents or one or two topics: it reads
  fewer pages from the disk.
- **Cold, at 256 postings, it costs 1.0 to 1.6 ms** (15 to 26%) for the same
  predicates, and 0.5 ms when half the documents match. Today's cold search
  is no slower at 256 postings than at 64, though it reads four times as
  many codes, so its cost is not set by the codes it reads. A likely reason,
  not checked, is the kernel's read-ahead: reading a quarter of the postings
  touches most of the value log's pages in runs, which the kernel reads
  ahead in large blocks, while a tenth of their matches is scattered single
  pages, each a read of its own.

On FiQA, then, 4a is not worth building. In memory it saves nothing at the
default probe. From a disk it helps or hurts by more than it ever saves in
memory, depending on how many postings are read, for a reason not yet
understood. It is not built (decision 8).

## Part 5. Knowing where the matches are (measured; nothing built)

### The question

Parts 1 to 3 decide how much to read. They cannot avoid reading a posting
that holds no matches, and a posting holding a single match is still read
whole. Knowing where the matches are, before paying for a posting, would fix
both.

There are two places that knowledge can come from:

- **A per-posting match bitmap**, kept beside each posting: the documents
  with chunks in it. A search intersects it with the predicate's matches
  before reading anything. It is described at the end of this part. Its cost
  is coupling: the vector index would depend on the field index's row ids.
- **The posting's own keys.** Reading a posting takes two steps (Part 4):
  the keys, then the codes. A key is the posting's id followed by a
  document's id, so once the keys are read, the search knows which documents
  the posting holds and can check them before reading any code. Nothing is
  stored, so nothing has to be kept correct. The storage layer needs only a
  generic step that reads the codes of the keys a caller keeps
  (`KVStore::read_scanned_values`); it never learns what a predicate is.

Using the keys, a search can choose what to read in two ways. **Keys first,
by posting** reads the codes of every posting that holds at least one match
and skips the rest. Since a posting's codes usually lie together, the merged
reads stay as they are. **Matches only** reads just the matches' codes, which
is Part 4a.

### How the matches sit

How many of the postings an inline search reads hold no match decides what
any of these can save. For a predicate unrelated to the documents' topics
that matches a share `s` of the store, a posting of about 100 documents holds
no match with chance about `(1 − s)¹⁰⁰`:

| Share of documents matched | Postings with no match |
|---:|---:|
| 0.5% | 61% |
| 1% | 37% |
| 3% | 5% |
| 6% | 0.2% |
| 10% | about 0 |

The planner sends a predicate matching fewer than about 4,600 documents, 8%
of FiQA, to the exact path. So a spread predicate searched inline matches
more than that, and finds a match in nearly every posting. A
**topic-linked** predicate, such as `category = 'sports'` with a finance
query, is the case that could differ: its matches crowd into some regions of
the store and leave others empty.

The frozen eval measures both (`MINNAL_BENCH_POSTING_MATCHES=1`,
`eval/frozen_eval/posting_matches.rs`). It uses FiQA, 57,600 documents in 981
postings, with gemma, 1-bit codes, one client, on tmpfs. Two kinds of
predicate are built on a namespace of their own over the eval's keys, so the
check goes through the row map:

- **spread**: keep 1 document in `k` by row;
- **topic**: give every document the topic of the nearest of 40 evenly spaced
  documents, by whole-document embedding, then keep the largest topic, the
  two largest, or the third largest.

Every one of the 648 queries runs each predicate as the doc store's `auto`
strategy does, with the adaptive probe: the planner's path, then the inline
search, which can hand over to the exact path. The postings an inline search
read are then examined. The waves read postings nearest first, so they are
the nearest postings, as many as the search reported.

| Predicate | Matches | max_probes | Postings read | With no match | With 1 or 2 | Entries in postings with no match |
|---|--:|--:|--:|--:|--:|--:|
| 1 in 2 | 28,800 | 64 | 64 | 0% | 0% | 0% |
| 1 in 2 | 28,800 | 256 | 256 | 0% | 0% | 0% |
| 1 in 10 | 5,760 | 64 | 132 | 0.1% | 2.0% | 0% |
| 1 in 10 | 5,760 | 256 | 256 | 0.1% | 1.9% | 0% |
| Two largest topics | 10,816 | 64 | 87 | 5.2% | 8.8% | 4.3% |
| Two largest topics | 10,816 | 256 | 256 | 3.9% | 8.0% | 3.4% |
| Largest topic | 6,674 | 64 | 131 | 10.3% | 15.1% | 9.0% |
| Largest topic | 6,674 | 256 | 256 | 8.4% | 14.4% | 7.4% |

Where more postings were read than `max_probes`, the adaptive probe read on
until it had 1,000 matching documents. The other two predicates, 1 in 40
(1,440 matches) and the third-largest topic (3,775), took the exact path for
every query and read no postings. The inline searches handed over only 3
times in 648, for the largest topic at 64 postings.

Even the topic predicates leave few postings empty: at most a tenth of those
read, holding at most 9% of the entries. A query far from the topic reads its
nearest postings first, which hold few matches, and the waves then read on
into postings that hold many. A predicate narrow enough to leave most of its
reading empty takes the exact path.

### Three ways to read, compared

For every inline search, the eval reads the postings it read again, in four
ways, each timed from the scan to the end of the check:

1. **today**: every posting's keys and codes, then the check;
2. **keys first, by posting**: the keys, the check, then the codes of the
   postings holding a match;
3. **matches only**: the keys, the check, then the matches' codes;
4. **bitmap bound**: the keys and codes of the postings holding a match, then
   the check. This is what a per-posting bitmap would read, leaving out the
   cost of the bitmap itself, so no bitmap can do better.

Scoring is left out: only matches are scored, and every way finds the same
matches. The four run in an order that changes from query to query, so none
always runs first. The table gives the mean per inline search, in ms. Two
runs agreed within 0.05 ms.

| Predicate | max_probes | Today | Keys first, by posting | Matches only | Bitmap bound |
|---|--:|--:|--:|--:|--:|
| 1 in 2 | 64 | 0.62 | 0.63 | 0.57 | 0.58 |
| 1 in 2 | 256 | 1.55 | 1.60 | 1.52 | 1.51 |
| 1 in 10 | 64 | 0.98 | 0.99 | 0.76 | 0.95 |
| 1 in 10 | 256 | 1.55 | 1.59 | 1.21 | 1.53 |
| Two largest topics | 64 | 0.74 | 0.75 | 0.64 | 0.70 |
| Two largest topics | 256 | 1.56 | 1.56 | 1.32 | 1.47 |
| Largest topic | 64 | 0.98 | 0.97 | 0.77 | 0.89 |
| Largest topic | 256 | 1.55 | 1.54 | 1.22 | 1.42 |

Three findings:

- **A bitmap would save at most 0.13 ms**, about 8% of this step, for the
  largest topic at 256 postings, and less everywhere else. The postings it
  skips are too few to matter.
- **Keys first, by posting, saves nothing.** It skips the codes of the same
  few postings, and splitting the read into two steps costs about as much as
  that saves.
- **Matches only saves the most here**: 0.03 to 0.05 ms when half the
  documents match, and 0.10 to 0.34 ms, 10 to 22%, for the other
  predicates. It skips every rejected code, in empty postings and full ones
  alike, so it covers both of the bitmap's aims: a posting with no match
  costs only its keys, and a posting with one match reads one code.

These ways are timed with a check of their own after the read, which a real
search does not make: it checks inside the scoring. Matches only must make
that pass, so this table overstates what it saves. In whole searches the
saving disappears at the default probe (Part 4a).

### What follows

The bitmap is not worth building for FiQA-sized stores. Its best saving is
0.13 ms of a search of about 3.5 ms, and it would tie the vector index to the
field index, add work to every chunk write and need the correctness rules
below.

Matches only (Part 4a) looked like the change worth making, but measured in
whole searches it saves nothing at the default probe with the codes in
memory, and from a disk it helps at 64 postings and hurts at 256. It is not
built either.

One case is not measured, and it is where the bitmap could still earn its
keep: a large store with a topic-linked predicate too broad for the exact
path. A predicate matching 300,000 documents of a 1M-document store, packed
into one region, would cost the exact path about 170 ms. An off-topic search
could read up to the 4,096-posting ceiling. Read as today, an empty posting
costs its keys and codes, about 6 µs (Part 4), so 4,096 empty postings cost
about 24 ms, against about 1 ms with a bitmap. A store of that size would
need its own measurement first.

### Two ideas ruled out

- **Per-posting fingerprints of document keys.** Each posting could keep
  short hashes of its documents' keys, avoiding row ids. But a search would
  first have to turn every match into a key and hash it, about 0.1 µs per
  match, or about 5 ms for 50,000 matches. A short fingerprint is also too
  coarse: at the sizes searched inline, a 16-bit one lets almost every
  posting through.
- **Remembering which postings were empty for a predicate.** A later search
  with the same predicate could skip them. But any write could put a match
  into a skipped posting, which the search would then miss with no error,
  unless every write cleared what was remembered.

### The per-posting match bitmap (not built)

Each posting would keep a bitmap of the documents with chunks in it. Before
reading a posting, a search intersects that bitmap with the predicate's
matches, and then:

- **skips a posting with no matches**, without reading it;
- **reads a posting with a few matches by key**: the intersection names the
  matching documents, so the search reads only their entries;
- **sizes waves from exact match counts**, instead of a measured rate.

A bitmap that misses a document makes the search skip a match, with no error:
a silent wrong answer. A bitmap with an extra document costs only a wasted
read. So the bitmap need only be a **superset** of the documents with chunks
in the posting, and that is much easier to keep right:

- **A bit is set before the chunk is written.** Every path that puts a chunk
  in a posting sets the document's bit first: writes, splits, merges,
  reassignment and rebuilds. A crash between the two leaves an extra bit,
  which is safe.
- **Bits are cleared lazily.** A deleted or moved document leaves a stale bit,
  costing a wasted read until the posting is next rewritten by a split, a
  merge or a rebuild, which writes its bitmap fresh.
- **A lost or damaged bitmap is rebuilt** from the posting's keys. Until then,
  a search treats the posting as holding every document and reads it whole.

Memory is small, about 2 to 3 bytes per entry, or about 9 MB for 3M entries.
The real cost is coupling: the vector index would depend on the field index's
row map, and in `str`, `uuid` and `u128` stores every chunk write would need
its document's row id.

## Where the code goes

`service/mod.rs` is over the 800-line limit, so new code goes in new files
under `semantic_search/service/`:

- **`exact.rs`** (built): the exact path, scoring through `pass2.rs`, which
  Pass 2 shares.
- **`probe_waves.rs`** (built): sizing wave 1, the later waves and the
  stopping rules, for filtered and unfiltered searches alike (`Waves`), and
  the documents the waves found (`Found`).
- **`pass1.rs`** (built): scoring one wave's entries, which every wave shares.
- **`doc_filter.rs`** (built): the `DocFilter` trait, the test on documents
  Pass 1 checks its entries with, a batch at a time.
- **`filter_plan.rs`** (built): the cost model, the planner (`plan`), the
  test for handing over mid-search (`exact_is_cheaper`, which `Waves` calls
  between waves), and the filtered search that can hand over
  (`search_filtered_with_report`).

`search_with_report` runs every search, filtered or not, through the waves
and returns its `ProbeReport` beside the results; `search` is the same search
without the report. Under `fixed`, or when wave 1 is enough, it reads one wave
and scores its documents in the scan's own buffers. Only from a second wave on
are documents merged by id, keeping each one's best chunk.

The doc store's `search_semantic_filtered` runs the plan: it counts the
matches (the field index's `total`), takes the path (`filter_path`: `exact`
and `inline` as named, `plan` under `auto`), and runs the
inline search with the match count, so the waves can hand over. After a
hand-over it turns the matches into keys and runs the exact path, as it does
when the plan chose it. `semantic_search` sees only a test on a key and a
count, never the row map: the row filter is passed as a `DocFilter`.

The three search settings are in each store's `vector_index.search`, with
defaults in `defaults.rs` and the usual config-file mapping, sample entry and
config report row: `probe_strategy` (`fixed` or `adaptive`), `probe_ceiling`
and `filter_strategy` (`auto`, `exact` or `inline`). Like `max_probes`, they
are copied into a store's schema when it enables semantic search, so the
server's `[semantic_search.search_defaults]` sets them for new stores only. A
request can override all three. The search strategies' types are in
`vector_index/search_strategy.rs`.

## How it is judged

1. **The exact path matches brute force** (built). A unit test checks that it
   returns the same documents, scores and order as an indexed search that
   reads every posting and hands every match to Pass 2. A doc-store test
   checks that it returns exactly the matches in `u64` and `str` stores.
   Another checks that it finds every match while a search reading one
   posting does not.
2. **Waves stop as specified** (built). Unit tests check how wave 1 is
   sized, how later waves are sized, and each stopping rule. Search tests
   check that an adaptive search returns exactly what a fixed search of the
   postings it read returns, which fails if documents met in several waves
   lose their best chunk, and that a filtered search reads on until it has
   its target, or reads everything and returns what the exact path returns.
3. **The planner and the hand-over** (built). Unit tests check that a
   predicate matching at most `T` documents always takes the exact path,
   that `exact` and `inline` are obeyed, that `auto` crosses from exact to
   inline once as the matches grow, and that the hand-over follows the
   measured rate. A search test checks that a filtered search whose first
   wave finds no match hands over, and that one whose matches are too many
   to score never does and equals the search without the count. A doc-store
   test checks `exact` and `inline` by name.
4. **A selectivity sweep on FiQA**, with gemma and qwen. Every document gets a
   synthetic field in two forms: *independent* (a hash of the id) and
   *topic-linked* (the document's cluster under a k-means of its
   embeddings). Predicates select 0.1%, 0.3%, 1%, 3%, 10%, 30% and 70% of the
   documents. The BEIR test queries are run against matching and opposing
   topics. For each strategy, for `auto`, and for the inline search with a fixed probe, the
   sweep records:
   - recall@10 and recall@100 against the exact filtered ranking;
   - nDCG@10, @20, @30, @40, @50 and @100, where the judged documents fall
     inside the matches;
   - latency at 1 and 16 clients;
   - entries and postings read, waves, and the strategy chosen;
   - postings read that held no match, which decides Part 5.
5. **The cost constants** come from the sweep's single-client runs, and the
   crossover is checked: `auto` should be within about 10% of the cheaper
   forced strategy at every selectivity. Done on FiQA with the frozen eval's
   spread and topic predicates (Part 3, *Measured*); the full sweep, with
   qwen and 16 clients, is still to run.
6. **Without a predicate:**
   - at the default settings on FiQA and `musics_200k`, `adaptive` reads the
     same postings and returns the same results as `fixed`, and the engine
     benchmark's search numbers do not change;
   - on FiQA at `max_probes` 8, 16 and 32, `adaptive` against `fixed`:
     candidates, postings read, nDCG at every cutoff, and latency. This shows
     what a full pool is worth when the nearest postings are too few;
   - the same on a store of long documents, if a corpus with judged queries
     is found. FiQA's documents are too short to come up short at the
     defaults.

## Order of work

1. Part 1, the exact path, taken when `|M| ≤ T`. Built.
2. Part 2: the waves, the stopping rules, the `probe_strategy` and
   `probe_ceiling` settings, and the response's `probe` and `filter` objects.
   Built.
3. Part 3: the planner, the `filter_strategy` setting and the switch to the
   exact path mid-search, with its cost constants from the frozen eval's
   FiQA sweep. Built.
4. Part 4: the per-entry costs measured; the batched check built (4b). Lazy
   checks are not built, for the reasons given under *Decisions*.
5. Part 5: where an inline search's matches sit, measured on FiQA. The
   per-posting bitmap is not built.
6. Part 4a, reading only the matches' codes: measured in whole searches,
   warm and from a disk, and not built (decision 8).

## Decisions

Each question the design raised, and how it was settled. The measurements
under each part's *Measured* can still revisit them.

1. **The target.** A search widens until it has `first_pass_top_k`
   candidates, the pool the store's settings ask for, rather than only
   `top_k`, which would be cheaper but leave Pass 2 a smaller pool to rank.
   This applies to filtered and unfiltered searches alike.
2. **The ceiling's default.** 4,096 postings, the largest `max_probes`
   allowed, rather than a multiple of `max_probes`.
3. **Reporting a short pool.** The response's `probe.complete: false` alone,
   with no warning log or header.
4. **Lazy document checks.** Not built: with the batched check they would
   save under 0.1 ms per search, and they would move the check after scoring,
   which the pre-filter rule does not allow.
5. **The default probe strategy.** `adaptive`, which costs nothing where the
   nearest postings already hold enough and fills the pool where they do not.
   `fixed` bounds a search's cost by `max_probes` and is set per store.
6. **Wave sizing.** Each wave allows a quarter of headroom over the estimate
   and is at least half of everything read so far.
7. **Entries per hold of the row map's lock.** 128, in tasks cut at the
   floor's size, which cuts a write's tail wait three- to fourfold at light
   search load for no measured search cost (4c). A tail near 1 ms under a
   fully busy pool remains; only a row map read without a lock would remove
   it.
8. **Reading only the matches' codes (4a).** Not built. In whole searches on
   FiQA at the default 256 postings it saves at most 0.07 ms with the codes
   in memory and costs 1.0 to 1.6 ms with them read from a disk; it pays only
   from a disk at 64 postings (0.9 to 2.0 ms). Worth measuring again only on
   a store too large for memory, together with why today's read from a disk
   costs no more at 256 postings than at 64.

The planner's setting, `filter_strategy`, defaults to `auto` and is a store
setting as well as a request override, so a store can opt out of the cost
model.

## Prior art

- **AlloyDB AI** has three strategies:
  - *pre-filtering*, used when "filters are very selective";
  - *inline filtering*, which computes distances only "for vectors that match
    the metadata filtering conditions", using a bitmap from a B-tree index
    during the ScaNN scan, for medium selectivity;
  - *post-filtering*, for filters most rows pass.

  Its *adaptive filtering* chooses between them at execution time, because
  the planner's statistics "aren't always accurate or up to date", and can
  switch from inline to pre-filtering mid-query. Neither source gives numeric
  thresholds, and neither says whether its inline scan widens until enough
  rows pass.
  ([adaptive filtering](https://docs.cloud.google.com/alloydb/docs/ai/adaptive-filtering),
  [inline filtering](https://cloud.google.com/blog/products/databases/enhancing-alloydb-vector-search-with-inline-filtering-and-enterprise-observability))
- **pgvector 0.8** added *iterative index scans* for "overfiltering": with
  `ivfflat.iterative_scan` on, an IVFFlat scan keeps probing lists until
  enough rows pass the filter or `ivfflat.max_probes` is reached. It can still
  return fewer rows than asked for, and the caller sees only the shorter
  result. The adaptive probe here is the same idea, with each wave sized from
  the measured match rate, and with a shortfall reported.
  ([pgvector 0.8.0 release](https://www.postgresql.org/about/news/pgvector-080-released-2952/))
