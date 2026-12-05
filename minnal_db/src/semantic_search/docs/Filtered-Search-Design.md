# Filtered semantic search: choosing a strategy and widening the probe

Status: Part 1, the exact path, is built. A search takes it when its
predicate matches at most `first_pass_top_k` documents. The rest is a
proposal, and its open questions are listed under *Decisions*.

A filtered semantic search answers a question like "documents about mortgage
refinancing whose `region` is `EU`". It has two parts:

- the **predicate**, a condition on indexed fields;
- the **query**, a text whose meaning the results should be close to.

minnal evaluates the predicate first. When it matches few documents, minnal
scores each of them directly. Otherwise it runs its two-pass vector search,
skipping every document the predicate rejects. This document explains why
that search can hand its second pass too few candidates, and why it does more
work than needed when the predicate matches many. It describes three changes:

1. An **exact path** for predicates that match few documents (built).
2. A **planner** that picks a strategy from the number of matches.
3. An **adaptive probe** that keeps reading postings until it has found enough
   matching candidates.

The adaptive probe is not only for predicates. An unfiltered search can also
hand Pass 2 fewer candidates than the store asks for, on a store of long
documents or when a request lowers `max_probes`. So whether a search widens is
a store setting, `probe_strategy` (`fixed` or `adaptive`), kept in its schema
beside `max_probes` and applied to every search of the store (Part 2,
*Without a predicate* and *Choosing the probe strategy*).

Two further parts are built only if measurement calls for them: a cheaper
check per entry read (Part 4), and a per-posting record of which documents a
posting holds, so a search can skip postings with no match (Part 5).

The approach follows the filtered search of AlloyDB AI and the iterative index
scans of pgvector (*Prior art*, at the end).

## Terms used here

- **Posting**: one cell of a store's IVF partition. Every chunk embedding is
  filed under one posting, and each posting has a **centre**. Postings hold
  about 128 chunks each, and never more than 256 (the split limit).
- **Entry**: one record in `{ns}_sparse_vector`, keyed
  `posting_id (4 bytes) ‖ doc_id`. It holds one document's chunk codes in that
  posting. A search's cost is counted in entries read.
- **Probe**: a posting that a search reads. A search reads the `max_probes`
  postings whose centres are nearest the query (default 256), or every posting
  in a store that has fewer. Part 2 lets it read more.
- **Pass 1**: scores each probed entry from its short chunk codes, gives each
  document its best chunk's score, and keeps the best `first_pass_top_k`
  documents (default 1,000) as **candidates**.
- **Pass 2**: rescores the candidates from their whole-document codes and
  returns the best `top_k` (default 100).
- **Matches**: the documents the predicate accepts. `|M|` is how many there are.
  The field index gives this number exactly, before the search starts.
- **Selectivity**: `|M|` as a share of the store's documents. A *selective*
  predicate matches a small share.
- **Fill**: whether a search returns `top_k` results. A search is *under-filled*
  when it returns fewer while more matches exist.

## How a filtered search runs

`DocStore::search_semantic_filtered` (`doc_store/semantic_search.rs`) works in
two phases:

1. **Evaluate the predicate.** `Database::query_filter`
   (`db/indexing/row_filter.rs`) evaluates it against the field indexes and
   returns a membership test, `RowFilter`, with the number of matches, `|M|`.
   If at most 10,000 documents match, the test is a set of their keys.
   Otherwise it keeps the field index's row bitmap, and turns each key it is
   asked about into its row id:
   - in a `u64` store, by computing the id from the key;
   - in other stores, by looking the key up in the row map.
2. **Search, in one of two ways:**
   - **At most `first_pass_top_k` matches:** the exact path (Part 1) scores
     every match by its whole-document code. Pass 1 would keep every match it
     found anyway, so it has nothing to add.
   - **More matches:** `semantic_search::service::search` chooses the
     `max_probes` nearest postings and reads every entry in them. Before
     scoring an entry it asks the test about the entry's document, and skips
     it on a no. This is **inline filtering**.

The inline test runs before Pass 1 picks its candidates. So it is a
**pre-filter in the scoring sense**: a rejected document never takes a
candidate's place.

Inline filtering has two problems.

**The candidate pool can be short, and nothing says so.** The choice of
postings ignores the predicate, so a match whose chunks all sit outside the
nearest `max_probes` postings is never seen. On FiQA a search reads about 28%
of the store's entries. A predicate matching 3% of the store, about 1,700
documents, can expect about 480 of them in the postings read: half the 1,000
candidates Pass 2 is meant to rank. A request that lowers `max_probes` can
lose more, down to fewer than `top_k` results. Either way the response looks
like a complete answer.

**The work does not shrink with the predicate.** Every probed posting is read
in full, values included, and the test runs only once an entry's code is in
memory. A predicate matching 2% of the store costs as much I/O as no
predicate.

## What the design must keep

- **The filter stays a pre-filter.** It is applied before candidates are
  chosen, never to the results (user constraint, 2026-11-28).
- **An unfiltered search costs no more when it already fills.** It reads
  more postings than `max_probes` only when the nearest `max_probes` postings
  hold fewer than `first_pass_top_k` documents, and only when its store's
  `probe_strategy` allows it.
- **The final ranking stays Pass 2's**: whole-document dense codes. The study
  in `pass2-vs-maxsim-study.md` found that two passes rank as well as scoring
  every document densely, within 0.0004 nDCG@10 on all eight model–dataset
  pairs, and better than MaxSim alone in five of them.
- **A search that cannot fill says so**, the way `degraded_fields` already
  reports an incomplete predicate index.

## Three strategies

Every filtered vector search, in minnal or elsewhere, is one of three
strategies, or a mix of them.

- **Pre-filter (exact).** Take the matches and score each one directly, with no
  index. The result is exact, and the cost grows with `|M|`, so this is right
  when `|M|` is small. minnal does this for predicates matching at most
  `first_pass_top_k` documents.
- **Inline filter.** Search the index and skip non-matching documents as they
  are scanned. minnal does this for larger predicates, with a fixed number of
  probes.
  It is cheap when matches are common: the nearest postings already hold
  plenty of them.
- **Post-filter.** Run the unfiltered search and drop non-matching results. It
  is the cheapest, and it under-fills as soon as the predicate rejects many of
  the top results. minnal does not do this and should not: it breaks the
  pre-filter constraint.

So no single strategy is best. Which one wins depends on `|M|`, and the
planner below decides at query time.

## Part 1. The exact path for selective predicates

### What it does

A search takes the exact path when its predicate matches at most
`first_pass_top_k` documents (`service/exact.rs`). The planner of Part 3 would
also send it larger predicates, where the exact path is cheaper than reading
postings. The exact path skips Pass 1 entirely:

1. Turn the matches into document keys, sorted (`Database::matching_keys`).
   In key-set mode the filter already holds them. That is always the case
   here, because `first_pass_top_k` is at most 10,000, the key-set limit. In
   bitmap mode they are resolved from the row bitmap (`keys_for_rows`), one
   row-map lookup per match.
2. Read the matches' whole-document codes with `get_dense_entries_batch`, 2,048
   at a time to bound memory. One code is about 800 bytes at 768 dimensions,
   so a batch is about 1.6 MB.
3. Holding a `SCORING_GATE` permit, score each code against the query with the
   Pass-2 estimator, and keep the best `top_k` in a heap (`service/pass2.rs`, which Pass 2 also
   scores through). Release the permit
   before reading the next batch, because a permit is never held across an
   `.await`.

A match with no dense code is skipped. Such a document is not yet embedded, or
has no text, so the indexed search would not find it either. A dense code
written against anything but the zero centre is skipped and counted, as in
Pass 2.

### Why it is exact

Every match is scored with the same estimator as the final ranking, so the
result is the true top `top_k` of the matches under Pass 2's score. It is never
worse than the indexed search, which can only miss documents. The study cited
above shows that dense scoring of every document ranks as well as the two
passes do.

### What it costs

The cost is about one point read and one 8-bit score per match. It reads no
postings and builds no Pass-1 estimators.

It also needs no routing epoch: whole-document codes are written against the
zero centre and do not depend on the partition, so a split or rebuild cannot
affect them.

On `musics_200k`, Pass 2 fetches and scores 1,000 candidates in 1.0–1.5 ms, so
the exact path costs roughly 1–1.5 µs per match. That figure is to be
confirmed at sizes up to tens of thousands, where `get_multiple` reads larger
batches (*How it is judged*).

## Part 2. The adaptive probe

### The idea

A fixed probe count usually suits an unfiltered search: postings are bounded
in size, so 256 postings bound the work and give known recall. The exceptions
are covered at the end of this part, in *Without a predicate*.

A filtered search needs something else: a number of *matching* candidates. On
average the nearest postings hold matches in proportion to selectivity. So a
search that wants `T` matching candidates must read about `T × E / |M|`
entries, where `E` is the store's total entry count. When selectivity halves,
the read doubles.

The adaptive probe reads postings nearest first, in **waves**, and stops once
it has found enough matching documents. The rest of this part goes through,
in order: the target, the waves, the stopping rules, how each wave is sized,
and what the response reports. It ends with the same probe applied to an
unfiltered search, and the store setting that chooses between a fixed and an
adaptive probe.

### The target

The search stops widening once Pass 1 has found **`T` = `first_pass_top_k`
distinct matching documents**. That is the same number of candidates an
unfiltered search hands to Pass 2. The filtered search simply honours the
existing setting rather than adding a new one.

`T` is always smaller than `|M|`, because the planner sends every predicate
with `|M| ≤ T` to the exact path (Part 3). With that few matches, Pass 1 would
have nothing to choose between: every match it found would become a candidate.
See *Decisions* for the option of stopping at `top_k` instead.

### Waves

The postings are ranked by centre distance once, at the start. That ranking is
the exact scan of every centre that probing already does: about 9 µs at 256
postings, and linear in their number. Wave 1 is the first `max_probes`
postings, exactly what the search reads today. A predicate that matches
plenty therefore costs what it costs now.

After each wave, the search:

1. scores the wave's entries, skipping non-matches as now;
2. merges each document's best chunk score into what earlier waves found (a
   document can have chunks in more than one wave);
3. counts the distinct matching documents found so far, `m`.

### Stopping rules

The search stops widening as soon as any of these holds:

- `m ≥ T`: enough candidates.
- `m` = `|M|`: every match has been found, so reading on cannot add one. This
  rule is exact, because `|M|` comes from the field index.
- The **probe ceiling** is reached (below).
- Every active posting has been read.

Then Pass 1 keeps the best `T` of the `m` documents found, and Pass 2 runs as
now.

### Sizing the next wave

The search measures its own **match rate**: matching documents found per entry
read, `r = m / entries read`. The next wave must supply about `(T − m) / r`
more entries. The search takes postings in distance order until their entry
counts reach that number. These counts are exact and already in memory (the
`CountTable` behind `posting_entries`).

Two guards keep the number of waves small:

- **A wave is at least as large as the one before.** So a search with a
  shrinking rate still grows geometrically, and reaching the ceiling takes
  about `log₂(ceiling / max_probes)` waves.
- **A wave that finds no match uses the store-wide rate `|M| / E`** in place
  of `r`, which would be zero.

### Why the measured rate and not selectivity

Selectivity says how many matches there are, not where they are. Three cases
show the difference:

- **Independent predicates**, such as a tenant id or a date range, scatter
  their matches across postings in proportion to selectivity. The measured
  rate and `|M| / E` agree.
- **Positively correlated predicates**, such as `category = "finance"` with a
  finance query, put many matches in the nearest postings. The measured rate
  is high, so wave 1 often suffices even at low selectivity.
- **Negatively correlated predicates**, such as `category = "sports"` with a
  finance query, put few matches near the query. The measured rate is far
  below `|M| / E`, so the search widens quickly, or switches to the exact path
  (Part 3).

This is the reason AlloyDB gives for its adaptive filtering: statistics
gathered ahead of time "aren't always accurate". The rate a search observes in
its own postings is.

### The probe ceiling

`probe_ceiling` caps the postings a search reads. It is a
posting count, like `max_probes`, because a posting count is what the store's
search settings already use. Its default is 4,096, the existing upper limit
for `max_probes`. For a filtered search, the planner's switch to the exact
path (Part 3) usually stops expansion long before that. An unfiltered search
has no such switch, so the ceiling is its only bound besides the store's size.

### What the response reports

Every search response, filtered or not, gains a `probe` object:

| Field | Meaning |
|---|---|
| `strategy` | `fixed` or `adaptive`, as resolved for this request |
| `postings_read` | postings Pass 1 read (0 for the exact path) |
| `waves` | waves read (0 for the exact path) |
| `candidates` | documents Pass 1 found; with a predicate, matching ones |
| `complete` | `false` when Pass 1 stopped with fewer than `T` candidates while unread postings could hold more |

A filtered search's response also has a `filter` object:

| Field | Meaning |
|---|---|
| `strategy` | `exact`, `inline`, or `inline_then_exact` |
| `matches` | `|M|`, from the field index |

`complete: false` is the signal that is missing today. It says Pass 2 ranked a
short pool. The results themselves are short only when `candidates` is also
below `top_k`. Whether this should be reported more strongly, for example as a
warning header, is a decision below.

### Concurrency and the routing epoch

Every wave is a separate scan, and scans are `.await`s. So the search releases
its scoring permit after each wave and takes it again for the next. This
follows the scoring gate's rule: never hold a permit across an `.await`.

The search holds the routing epoch across all its waves, because every wave
must use the same partition snapshot. A split's `publish` waits for searches
that entered the epoch before it, so a widening search delays a publish for
its own duration. This is bounded by the probe ceiling and by the switch to
the exact path. The epoch does not hold up other searches or writes, because
entering it never waits.

### Without a predicate

An unfiltered search can come up short too, for a different reason: probing
counts postings, but Pass 1 counts documents. An entry is one document's
chunks in one posting, so a posting holds as many documents as it has entries,
and that depends on how many of its roughly 128 chunks each document owns:

- **Short documents** own a few chunks per posting, so a posting holds many
  entries. `musics_200k` has 208,364 entries in 1,397 postings, about 150 per
  posting, so its 256 nearest postings hold about 38,000 entries, far more
  than 1,000.
- **Long documents** own many chunks per posting, because a document's chunks
  are close in meaning and are filed together. At 40 chunks per document in a
  posting, a posting holds about three entries, and 256 postings hold about
  800 documents: fewer than `first_pass_top_k`.
- **A request that lowers `max_probes`** for speed, or raises
  `first_pass_top_k`, can come up short on any store.

In each case Pass 2 ranks fewer candidates than the store's settings ask for,
and the response does not say so.

The adaptive probe handles this with the machinery above, with "every
document" in place of the predicate's matches:

1. **The target** is still `T` = `first_pass_top_k` distinct documents.
2. **Wave 1 is sized before anything is read.** Since an entry is one document
   in one posting, the entries of a set of postings are an upper bound on the
   documents they hold, and the `CountTable` has every posting's entry count
   in memory. Wave 1 takes the `max_probes` nearest postings, then more in
   distance order until their entries reach `T`. On a store of short documents
   at the default settings, that is exactly the postings read today.
3. **Later waves are needed only for duplicates**: a document with entries in
   several of the postings read counts once. The measured rate is distinct
   documents per entry read, at most 1, and the next wave is sized from it as
   in *Sizing the next wave*.
4. **The stopping rules** are `m ≥ T`, the probe ceiling, and every posting
   read. The rule `m = |M|` has no counterpart, because the store keeps no
   count of the documents it has indexed. A store with fewer than `T`
   documents therefore reads every posting, up to the ceiling. Such a store is
   small: at 50 chunks per document, 1,000 documents fill about 400 postings.

When wave 1 is enough, which is every case where today's search already
fills, this adds no reads. It adds a sum of entry counts held in memory, and a
count of distinct documents that Pass 1's grouping by document already
produces.

Filling the pool does not by itself make the ranking better. The documents a
wider probe adds are further from the query, and the pass-2 study measured a
pool of 1,000, not what a shorter pool loses. Whether the wider read pays for
itself on unfiltered searches is a measurement (*How it is judged*), and the
setting below lets a store decline it.

### Choosing the probe strategy

Whether a search may widen is a store setting, `probe_strategy`, in its
schema's `vector_index.search` beside `max_probes`. It has two values:

- **`fixed`**: read the `max_probes` nearest postings and stop. A query's
  cost is bounded by `max_probes`. A short pool is reported, not repaired.
- **`adaptive`** (the proposed default): read wave 1 as above, then widen
  until there are `T` candidates, up to `probe_ceiling` postings.

The one setting governs filtered and unfiltered searches alike, so a store has
a single rule for how far a search may read. Like the other search settings
it changes no stored data, so it can be changed at any time, and a request can
override it. `probe_ceiling` sits beside it, defaults to 4,096 (the upper
limit for `max_probes`), and must be at least `max_probes`.

`adaptive` is the proposed default because it costs nothing where wave 1
already fills, as it does on FiQA and `musics_200k` at the default settings.
Under it, a store gets a full pool when it needs one without any tuning.

With a predicate, `fixed` also changes the planner's choice (Part 3): an inline
search then reads wave 1 and nothing more, so its cost is `c_entry × W₁`
whatever the selectivity. The planner still sends every predicate with
`|M| ≤ T` to the exact path. Above that it compares the exact path with that
fixed cost. So a mid-selectivity predicate can under-fill, and the response
reports it. That is the trade a store makes by choosing `fixed`: a bounded
cost per query rather than a full pool.

## Part 3. The planner

### Inputs

The planner runs after the predicate and before any posting is read, and it
needs three numbers, all already in memory:

- `|M|`, from the predicate's outcome (`QueryOutcome::total`);
- `E`, the store's total entries, summed from the `CountTable`;
- the entries in the first `max_probes` postings: the work of wave 1.

### The cost model

Two costs are compared, in the same unit (time on one client):

- **Exact:** `c_exact × |M|`, where `c_exact` is the cost of reading,
  resolving and scoring one match.
- **Inline:** `c_entry × max(W₁, T × E / |M|)`, where `c_entry` is the cost of
  reading and scoring one entry and `W₁` is wave 1's entries.

This is the cost under `adaptive`. Under `fixed` the inline cost is
`c_entry × W₁` alone (Part 2, *Choosing the probe strategy*).

The planner picks the smaller, with one rule ahead of the model: when
`|M| ≤ T` it always takes the exact path, since Pass 1 has no selection to
make. That rule is built, with Part 1.
Both constants are measured and fixed in `defaults.rs`, not user settings.

An estimate from the measurements in `Pass1-Latency-And-Code-Width-Design.md`
(`musics_200k`, one client, 1,024 probes: 18.3 ms for 161,049 entries, about
1.5 ms of it Pass 2) is:

- `c_entry` ≈ 0.1 µs;
- `c_exact` ≈ 1.5 µs.

With these, and when wave 1 is not enough, the exact path wins while
`|M| < sqrt(T × E × c_entry / c_exact)`. With `T` = 1,000:

| Store | Entries `E` | Exact path while `|M|` below | As a share of documents |
|---|---:|---:|---:|
| FiQA (57,638 documents) | at most 173,000 | about 3,400 | about 6% |
| A store of 1M documents, 3 chunks each | about 3,000,000 | about 14,000 | about 1.4% |

These are estimates, to be replaced by measured constants.

The crossover grows with the square root of the store's size. So a large store
sends a smaller *share* of predicates to the exact path, but more documents. A
tenant filter on a multi-tenant store matches few documents per tenant and
takes the exact path.

### Switching mid-query

The planner's inline estimate assumes the matches are spread like the store.
A negatively correlated predicate breaks that assumption.

So after each wave the search re-estimates, from the measured rate, the inline
work still needed: `c_entry × (T − m) / r`. If that exceeds the exact path's
whole cost, `c_exact × |M|`, the search stops widening and runs the exact path
over all matches. The response reports this as `inline_then_exact`.

The work already done is not reused, because the exact path scores every match
anyway. It is bounded: the search switches as soon as the estimate says
inline is losing, and by then it has done at most about one wave more than the
planner expected. So the switch costs at most about twice the cheaper strategy.
AlloyDB does the same in one direction, switching from inline filtering to
pre-filtering when the filter turns out more selective than its statistics
said.

### Overrides

A per-request `filter_strategy` of `auto` (the default), `exact` or `inline`
forces a strategy. It is useful for evaluation, for comparing the two on a real
query, and as a way out if the model misjudges a workload. A request can also
override the store's `probe_strategy` and `probe_ceiling`. `inline` with
`probe_strategy: fixed` reproduces today's filtered search exactly.

## Part 4. A cheaper inline check (two options)

Part 2 makes an inline search read more postings when it needs to. This part
makes each entry it reads cheaper. The two options are independent, and only
measurement can say whether either is worth building.

### 4a. Skip non-matches before their values are read

Entry keys are `posting_id ‖ doc_id`. The LSM scan in `scan_prefixes` has each
entry's key and value-log pointer before it reads any value. Passing the
membership test into the scan, between the layer merge and pointer
resolution, would drop non-matching entries before their codes are read.

At 1,024 probes on `musics_200k`, value-log reads are 4.2 ms of an 18.3 ms
search. A predicate rejecting 90% of entries would save most of that. The LSM
key scan (about 8 ms) is unchanged, since it still visits every key.

There is one cost: the value log reads runs of nearby records with one `pread`
(gaps up to 512 bytes). Skipping entries breaks runs, so more, smaller reads
remain. A 1-bit code at 768 dimensions is about 100 bytes, so a rejected
neighbour or two still falls inside the gap, and most runs survive at moderate
rejection.

### 4b. Check documents lazily, after scoring

For a predicate matching most of the store, almost every check passes. Each
one still costs a row-map lookup under a read lock, for every entry, on every
scoring thread. Today's code takes that lock once per entry.

Two fixes, in increasing scope:

1. **Take the row-map read guard once per scoring task** (rayon's
   `for_each_init`), not once per entry. The semantics do not change.
2. **Score every entry, group by document, and check documents in score order
   until `T` have passed.** At 50% selectivity that is about 2,000 checks in
   place of one per entry (40,895 entries at 256 probes on `musics_200k`).
   The filter still runs before candidates are chosen, so the result is the
   same set as today's. But the check moves from "per entry, before scoring"
   to "per document, before the cut". That is the letter of the 2026-11-28
   constraint, though not its intent. So it needs the user's decision.

## Part 5 (if the sweep calls for it): knowing where the matches are

### What it adds

Parts 1–3 decide *how much* to read. They cannot avoid reading a posting that
holds no matches, and a posting holding one match is still read whole.

A **per-posting match bitmap** would fix both. It is a RoaringBitmap per
posting, of the row ids of the documents with chunks in it. Before reading a
posting, a search intersects its bitmap with the predicate's bitmap. Then:

- **A posting with no matches is skipped**, with no I/O.
- **A posting with a few matches is read by key.** The intersection names the
  matching documents, so the search reads their entries (`posting_id ‖ doc_id`)
  as point reads and leaves the rest of the posting unread.
- **Waves are sized from exact match counts**, not from a measured rate.

### Why it is not in the first build

The gain is smallest where the planner runs inline searches.

Take a predicate unrelated to the documents' topics that matches a share `s`
of documents. A posting holds about 128 chunks, roughly 100 documents. The
chance that it holds no match is about `(1 − s)¹⁰⁰`:

| Selectivity | Postings with no match |
|---:|---:|
| 0.5% | 61% |
| 1% | 37% |
| 3% | 5% |
| 6% | 0.2% |
| 10% | about 0 |

The planner sends predicates below the crossover to the exact path: about 6%
of documents on FiQA, about 1.4% on a store of 1M documents (Part 3). So an
inline search on such a predicate finds a match in nearly every posting, and
there is little to skip.

Reading by key helps more, but not by a clear margin. A point read costs about
1 µs, against about 0.1 µs per entry scanned. So reading a posting's matches by
key beats scanning it only while the posting holds fewer than about 10 of them.
That is near the inline range, not well inside it.

The case where the bitmap earns its keep is a **topic-linked** predicate, such
as `category = "sports"` with a finance query. Its matches gather in some
regions of the partition, and leave others empty. How often such searches run
inline, and how many empty postings they read, is what the sweep measures
(*How it is judged*).

### Keeping it correct: a superset, not an exact set

A bitmap that misses a document makes the search skip a match, with no error:
a silent wrong answer. A bitmap with an extra document only costs a wasted
read. So the bitmap must be a **superset** of the documents with chunks in the
posting, never exact. This makes it much easier to keep:

- **A bit is added before the chunk key is written.** Every path that puts a
  chunk in a posting adds the document's bit first: upserts, a split's and a
  merge's copies, reassignment, and a rebuild's drain. A crash between the two
  writes leaves an extra bit, which is safe.
- **Bits are removed lazily.** A delete or a move that leaves a stale bit
  costs a wasted read until the posting is next rewritten, by a split, a merge
  or a rebuild. Those write the posting's bitmap fresh, from the keys they
  wrote.
- **A bitmap that is lost or damaged is rebuilt** from the posting's keys
  before the posting is used. Until then, a search treats the posting as
  holding every document and reads it whole.

Memory is small. With about 100 scattered row ids per posting, each bitmap is
a sorted array of 2-byte values plus a container header: about 2–3 bytes per
entry, or about 9 MB for 3M entries.

The cost that remains is the coupling. The vector index then depends on the
field index's row map, and in `str`, `uuid` and `u128` stores every chunk
write needs its document's row id. Build it only if the sweep shows inline
searches reading many postings that hold no match.

## Where the code goes

`service/mod.rs` is over the 800-line limit, so the new code goes in new
files under `semantic_search/service/`:

- **`probe_waves.rs`**: wave 1's sizing, the later waves and the stopping
  rules, used by filtered and unfiltered searches alike.
- **`filtered.rs`**: the planner and the switch to the exact path.
- **`exact.rs`**: the exact path (built), scoring through `pass2.rs`, which
  Pass 2 shares.

`search()` gains a way to score one wave into an existing per-document state,
and an unfiltered search runs through the waves too. Under `fixed`, or when
wave 1 fills, it reads exactly one wave.

The doc store passes the filter and `|M|` down. The filter becomes a small
trait (contains, match count, keys) that `RowFilter` implements in `db`, so
`semantic_search` never sees the row map. The trait's keys method is
`keys_for_rows` in bitmap mode.

New search settings go into each store's `vector_index.search`, with their
defaults in `defaults.rs` and the usual config-file mapping, sample entry and
config report row:

- `probe_strategy` (`fixed` or `adaptive`);
- `probe_ceiling`, validated as at least `max_probes`.

Both are copied into a store's schema when it enables semantic search, like
`max_probes`, so `[semantic_search.search_defaults]` sets them for new stores
only. The cost constants are not settings.

## How it is judged

1. **The exact path equals brute force** (built). A unit test checks that it
   returns the same documents, scores and order as an indexed search that
   reads every posting and hands every match to Pass 2, and that a search
   reading one posting misses matches it finds. A doc-store test checks it
   returns exactly the matches in `u64` and `str` stores, with keys resolved
   from the bitmap. Another checks it finds every match while a search
   reading one posting does not.
2. **Waves stop as specified.** A unit test checks each stopping rule (`m ≥ T`,
   `m = |M|`, the ceiling, every posting read) on a small partition with known
   matches. A second checks the switch to the exact path on a predicate placed
   far from the query.
3. **A selectivity sweep on FiQA**, gemma and qwen. A synthetic field is added
   to every document in two forms:
   - *independent*: a hash of the id;
   - *correlated*: the document's cluster under a k-means of its dense
     embedding, so matches share a topic.

   Predicates select 0.1%, 0.3%, 1%, 3%, 10%, 30% and 70% of documents. Queries
   are the BEIR test queries, run against both matching and opposing topics.
   For each strategy, `auto`, and today's search, the sweep records:
   - recall@10 and recall@100 against the exact filtered ranking (dense scoring
     of every match);
   - nDCG@10, @20, @30, @40, @50 and @100 where relevance judgements fall
     inside the matches;
   - latency at 1 and 16 clients;
   - entries and postings read, waves, and the strategy chosen;
   - postings read that held no match, the measure that decides Part 5.
4. **The cost constants** come from the sweep's single-client runs, and the
   crossover is checked: `auto` should be within about 10% of the cheaper forced
   strategy at every selectivity.
5. **Without a predicate**:
   - at the default settings on FiQA and `musics_200k`, `adaptive` reads the
     same postings and returns the same results as `fixed`, and the engine
     benchmark's search numbers do not change;
   - on FiQA at `max_probes` 8, 16 and 32, `adaptive` against `fixed`:
     candidates, postings read, nDCG@10, @20, @30, @40, @50 and @100, and
     latency. This shows what a full pool is worth when the nearest postings
     are too few;
   - the same on a store of long documents, if a corpus with judged queries is
     found. FiQA's documents are too short to under-fill at the defaults.

## Order of work

1. Part 1, the exact path, with the rule `|M| ≤ T`. Built.
2. The sweep harness, measuring the inline search and a forced exact path.
   This confirms the under-fill and gives the constants, then the planner
   without waves (exact or inline) from them.
3. Part 2: waves, stopping rules, the `probe_strategy` and `probe_ceiling`
   settings, the switch, and the response's `probe` and `filter` objects. The
   unfiltered form can land first, since it needs no planner.
4. Part 4a or 4b, if the sweep shows the per-entry cost matters.
5. Part 5, posting match bitmaps, only if the sweep shows inline searches
   reading many postings that hold no match.

## Decisions

1. **Fill target.** Widen until `first_pass_top_k` candidates are found
   (proposed: the pool the store's settings ask for), or only until `top_k`
   (cheaper, with a smaller pool for Pass 2 to rank)? The answer applies to
   filtered and unfiltered searches alike.
2. **Probe ceiling default.** 4,096 postings (proposed, the existing cap on
   `max_probes`), or a multiple of `max_probes`?
3. **Reporting an incomplete search.** Only `probe.complete: false` in the
   body (proposed), or also a warning log or header, as `degraded_fields` has?
4. **Lazy document checks (4b, second fix).** They keep the filter ahead of the
   candidate cut but move it after scoring. Is that within the pre-filter
   constraint?
5. **Default probe strategy.** `adaptive` (proposed: no cost where the
   nearest postings already fill, a full pool where they do not), or `fixed`
   (today's bounded cost, with widening opted into per store)?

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
  result. The adaptive
  probe here is the same idea, with the wave size taken from the measured
  match rate and with the shortfall reported.
  ([pgvector 0.8.0 release](https://www.postgresql.org/about/news/pgvector-080-released-2952/))
