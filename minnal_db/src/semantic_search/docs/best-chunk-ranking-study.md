# Should a document's best chunk count in the final ranking?

minnal stores two kinds of embedding for a document: one of its whole text, and
one of each chunk, a window of a few sentences. A search uses the chunks to find
candidates and then ranks them by the whole-document embedding alone.

That embedding is an average of everything the document says. A profile listing
ten jobs, one of which is exactly what the query describes, is ranked on all
ten. The one passage that answers the query has a high score of its own, but
the final ranking ignores it. This study measures what happens when it counts.

## The setting

The search setting `chunk_weight`, written `w` here and lying between 0 and 1,
mixes the two scores:

```
final score = (1 − w) × whole-document score + w × best chunk's score
```

At `w` = 0 the best chunk is ignored. At `w` = 0.5 the final score is the plain
average of the two. Both scores estimate a dot product with the same query
vector, so they are mixed without rescaling. *Semantic-Search-Architecture.md*,
§4, *Ranking by the best chunk*, describes how a search computes it.

## Answer

- **It depends on the documents, so the default is 0.** Counting the best chunk
  ranks long freelancer profiles better, makes no measurable difference on
  scientific abstracts, and ranks short finance answers worse.
- **For the profiles, 0.5 is a good value with qwen and 0.3 a safer one with
  gemma.** Job briefs, the longer queries, gained nothing with gemma at 0.5.
- **Wider chunk codes gain more.** At 4 bits per dimension the profiles gain
  about 0.003 to 0.006 more nDCG than at 1 bit.
- **An indexed search takes the same time.** Scoring every match of a predicate
  takes three to five times as long, because each match's chunks must be read.

## How it was measured

nDCG scores a ranking from 0 to 1 by how near the top the relevant documents
are; the cutoff (@10 to @100) is how many results it looks at. Each query is
searched twice through minnal's own index, with `w` at 0 and above 0, and the
two nDCG values are subtracted. The tables give the mean difference. The range
in brackets is a 95% interval from 10,000 bootstrap samples of the queries: when
it includes 0, the difference may be chance.

| Collection | Documents | Chunks per document | Queries |
|---|---:|---:|---:|
| Freelancer profiles (`fair_freelancer`) | 4,019 | 9.5 | 396 |
| Scientific abstracts (BEIR SciFact) | 5,183 | 4.4 | 300 |
| Finance answers (BEIR FiQA) | 57,600 | 3.0 | 648 |

The settings are the defaults: 1-bit chunk codes, 8-bit whole-document codes and
`first_pass_top_k` 1,000. Searches read the nearest 256 postings on FiQA, 192 of
about 230 on the profiles and 128 of 138 on SciFact.

## Results

### At a weight of 0.5

| Collection, model | @10 | @20 | @30 | @40 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|
| Profiles, qwen | +0.022 | +0.020 | +0.021 | +0.023 | +0.022 | +0.026 |
| Profiles, gemma | +0.008 | +0.008 | +0.008 | +0.008 | +0.008 | +0.008 |
| SciFact, gemma | −0.003 | −0.001 | −0.001 | −0.003 | −0.004 | −0.001 |
| FiQA, gemma | −0.013 | −0.011 | −0.012 | −0.011 | −0.010 | −0.013 |

With qwen, the gain on the profiles is clear at every cutoff (@10: +0.013 to
+0.031). With gemma it is clear from @20 on, and just short of it at @10 (−0.001
to +0.018). No SciFact difference is distinguishable from 0. The FiQA loss is
clear at every cutoff (@10: −0.022 to −0.004).

For scale, nDCG @10 / @20 / @30 / @40 / @50 / @100 at each weight:

| Collection, model | `w` | nDCG |
|---|---:|---|
| Profiles, qwen | 0 | 0.696 / 0.677 / 0.664 / 0.655 / 0.650 / 0.635 |
| | 0.5 | 0.718 / 0.697 / 0.685 / 0.677 / 0.673 / 0.662 |
| Profiles, gemma | 0 | 0.677 / 0.661 / 0.652 / 0.646 / 0.642 / 0.639 |
| | 0.5 | 0.686 / 0.668 / 0.660 / 0.654 / 0.651 / 0.646 |
| SciFact, gemma | 0 | 0.788 / 0.792 / 0.794 / 0.797 / 0.798 / 0.800 |
| | 0.5 | 0.785 / 0.792 / 0.793 / 0.794 / 0.795 / 0.799 |
| FiQA, gemma | 0 | 0.476 / 0.502 / 0.515 / 0.522 / 0.527 / 0.541 |
| | 0.5 | 0.463 / 0.491 / 0.503 / 0.510 / 0.517 / 0.528 |

### At a weight of 0.3

| Collection, model | @10 | @20 | @30 | @40 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|
| Profiles, qwen | +0.017 | +0.017 | +0.018 | +0.020 | +0.018 | +0.021 |
| Profiles, gemma | +0.009 | +0.009 | +0.008 | +0.009 | +0.010 | +0.009 |
| SciFact, gemma | −0.001 | −0.001 | −0.001 | −0.002 | −0.002 | −0.000 |
| FiQA, gemma | −0.004 | −0.005 | −0.006 | −0.006 | −0.005 | −0.007 |

Both profile rows are clear gains at every cutoff. qwen gains less than at 0.5
and gemma about the same. FiQA loses about half as much, clearly from @30 on.

### Short queries and job briefs

The profile queries are of two kinds: 196 short ones, such as "CRO", and 200
titles and briefs of real projects. They behave differently with gemma:

| Model, queries | `w` | @10 | @20 | @30 | @40 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen, short | 0.5 | +0.018 | +0.021 | +0.023 | +0.022 | +0.023 | +0.029 |
| qwen, briefs | 0.5 | +0.026 | +0.020 | +0.019 | +0.023 | +0.022 | +0.023 |
| gemma, short | 0.5 | +0.023 | +0.021 | +0.021 | +0.020 | +0.023 | +0.020 |
| gemma, briefs | 0.5 | −0.005 | −0.005 | −0.005 | −0.004 | −0.005 | −0.004 |
| gemma, short | 0.3 | +0.019 | +0.014 | +0.015 | +0.017 | +0.018 | +0.015 |
| gemma, briefs | 0.3 | +0.001 | +0.003 | +0.002 | +0.002 | +0.001 | +0.002 |

The gemma briefs differ from 0 only at @50 with `w` = 0.5, a small loss. Every
other row's gains are clear at every cutoff.

### Wider chunk codes

A 1-bit code gives a coarse estimate of a chunk's score: its typical error is
0.015 to 0.021, against 0.002 to 0.003 at 4 bits. At `w` = 0 that error affects
only which candidates are found. Above 0 it enters the final score. The same
comparison at `w` = 0.5 with 4-bit codes, against `w` = 0 with 4-bit codes:

| Collection, model | @10 | @20 | @30 | @40 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|
| Profiles, qwen | +0.025 | +0.027 | +0.026 | +0.027 | +0.026 | +0.031 |
| Profiles, gemma | +0.013 | +0.014 | +0.012 | +0.013 | +0.014 | +0.014 |
| SciFact, gemma | −0.001 | −0.002 | −0.000 | −0.002 | −0.003 | −0.002 |
| FiQA, gemma | −0.007 | −0.008 | −0.007 | −0.006 | −0.005 | −0.006 |

The width is chosen when a store enables semantic search and is fixed
afterwards.

## Why it differs by collection

A document's best chunk is the highest of several scores, so a document with
more chunks has more chances at a high one. `pass2-vs-maxsim-study.md` measured
this bias on FiQA, where answers range from one sentence to many paragraphs:
ranked by the best chunk alone, the top 10 averages 5.7 chunks, against 4.1 for
the relevant answers. Counting the best chunk for half the score brings part of
that bias back.

The profiles are long and describe many separate things, which is the case
where an average over the whole text hides the relevant passage. That this is
why they gain is an interpretation. It was not tested on its own.

## What it costs

An indexed search has already scored the chunks to find its candidates, so the
weight adds only the averaging: 4.1 ms against 4.0 ms on FiQA (median, one
client), and 2.6 ms either way on the profiles.

A predicate that matches few documents is answered by scoring every match
instead of reading the index. That path reads no chunks at `w` = 0, and must at
any other weight. Median latency, one client:

| Collection | Matches | `w` = 0 | `w` = 0.5 | Added per match |
|---|---:|---:|---:|---:|
| FiQA | 1,440 | 1.1 ms | 3.8 ms | 1.9 µs |
| FiQA | 5,760 | 3.9 ms | 13.3 ms | 1.6 µs |
| FiQA | 28,800 | 18.6 ms | 62.3 ms | 1.5 µs |
| Profiles | 2,010 | 1.2 ms | 5.7 ms | 2.2 µs |

Under the default `filter_strategy`, `auto`, the search allows 1.55 µs more per
match and turns to the index at fewer matches. On FiQA at the default
`max_probes` it then took the faster path for every predicate whose matches
were near the query: 3.8 ms for 1,440 matches, and 3.1 to 3.7 ms from 2,880 to
28,800. For a predicate on one topic and queries about any other, it costs up
to about 1.4 ms more than reading the index would have, at a `max_probes` of 16
or 64: the search reads part of the index, judges the exact path cheaper, and
the two were about equal.

## Limits

- Three collections, all English. qwen was measured only on the profiles.
- The profiles' relevance judgements come with that collection and were not
  checked here.
- Weights 0.3 and 0.5 were compared on the same queries they are reported on,
  so the better of the two is a guide, not a tuned value.
- Chunks are windows of 4 sentences sliding by 2. Other sizes would change how
  many chances a long document gets.
- An indexed search knows only the chunks in the postings it read, so with a low
  `max_probes` it can miss a document's best chunk. These runs read a quarter
  of the postings on FiQA and most of them elsewhere.
- Latency was measured with one client, a warm cache and an NVMe disk.

## Reproduce

From `minnal_db/`, once per weight, with the frozen embeddings in place:

```sh
MINNAL_BENCH_DATASET=fair_freelancer MINNAL_BENCH_MODEL=qwen \
MINNAL_BENCH_CHUNK_WEIGHT=0.5 MINNAL_BENCH_LABEL=chunk-weight/qwen-0.5 \
  cargo test -p minnal_db --all-features --release --lib eval_frozen -- --ignored --nocapture --test-threads=1
```

`MINNAL_BENCH_PASS1_BITS=4` sets the code width, and `MINNAL_BENCH_ADAPTIVE=1`
adds the predicates and their timings. `eval_compare` compares two results.
