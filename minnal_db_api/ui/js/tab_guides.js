/**
 * tab_guides.js — the "What this tab shows" card at the top of each Admin tab
 * and each Vector Indexes sub-tab: what the tab is, what each part of it shows,
 * and notes on what to watch and what to do.
 *
 * Written for someone new to minnal: plain words, a term defined before it is
 * used, no history. The Rebuild and Code metrics sub-tabs have their own, longer
 * cards (vector_ops.js), which share their wording through explainDrift(),
 * explainRebuild() and explainCompare().
 */

/** A guide card: a title and its body (paragraphs and lists). */
function tabGuide(body, title = 'WHAT THIS TAB SHOWS') {
  return `<div class="admin-card tab-guide"><div class="admin-card-title">${title}</div>${body}</div>`;
}

/** A link that opens another Admin tab. */
function adminTabLink(id, label) {
  return `<a class="tab-link" onclick="switchAdminTab('${id}')">${esc(label)}</a>`;
}

// ── Admin tabs ───────────────────────────────────────────────────────────────

function guideStorage() {
  return tabGuide(`
    <p><b>What this tab is.</b> Where the server keeps your data on disk, and how much of that space is waste. Each store
      is a <b>namespace</b> with its own files. A write goes to the <b>write-ahead log (WAL)</b> first, and returns once the
      WAL is safely on disk. The key then goes into the namespace's <b>LSM tree</b> (sorted key files) and the value into
      its <b>value log</b>.</p>
    <ul>
      <li><b>Schema management.</b> Import a schema file (JSON) to create a store from it.</li>
      <li><b>Server.</b> Whether the server is up, and for how long.</li>
      <li><b>Storage stats.</b> The value log of every store added together: live data, garbage and the waste ratio.
        Garbage is the space held by values that were later overwritten or deleted. Value-log GC reclaims it.</li>
      <li><b>WAL.</b> The write-ahead log's files, and how much of it a restart would replay. Every entry below the
        <i>cut</i> is already in the LSM tree's files. WAL GC deletes the files below the cut.</li>
      <li><b>Vector index WAL.</b> A second log, for vector-index data. That data is bulky and can be rebuilt by
        re-embedding, so it is kept out of the main WAL.</li>
      <li><b>Namespace.</b> Select a store in the sidebar to see its LSM tree, value log and TTL settings.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li>A high waste ratio means value-log GC has not caught up yet. The GC worker runs on its own schedule. To run it
        now, use the ${adminTabLink('maintenance', 'System Maintenance')} tab.</li>
      <li>A large "To replay" means many writes are not yet in the LSM tree's files, so a restart would take longer. It
        usually shrinks by itself as the background workers flush the stores holding the cut.</li>
      <li>A WAL status of "stopped" means an fsync failed. Every write is refused until the server restarts. Check the
        disk, then restart the server.</li>
      <li>The values on this tab are read from disk, so they survive a restart. The counters on the
        ${adminTabLink('ops', 'Ops Metrics')} tab count only since the server started.</li>
    </ul>`);
}

function guideOps() {
  return tabGuide(`
    <p><b>What this tab is.</b> How busy the engine is and how fast it answers. The server samples every counter every
      few seconds and keeps the samples (for a day by default), so it can show rates and latency over time. The top half charts them;
      the bottom half lists the counters themselves, totals since the server started.</p>
    <ul>
      <li><b>Rates and latency</b> (top): operations per second and their p50, p95 and p99 latency, the embed queue, and
        the work behind writes (field-index changes, WAL fsyncs, bytes written, garbage collection). Pick
        <b>Engine</b> for everything together, or the store selected in the sidebar. The window sets how far back to look;
        the charts refresh every 10 seconds.</li>
      <li><b>Counters since startup</b> (bottom): engine-wide on the left, the selected store on the right. They are kept
        in memory, so a restart sets them back to zero.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li>Latency is timed inside the database, so it leaves out the network and JSON encoding. Each figure is within
        about 25% of the true value.</li>
      <li>A vertical line on a chart is a restart. Rates are not drawn across it, because the counters start again from zero.</li>
      <li>The embed queue should drain to 0 once writes stop. If it stays up while embeds per second is near 0, check the
        embedding service, and see the ${adminTabLink('vector', 'Vector Indexes')} tab.</li>
      <li>Field-index changes applied by writers means the field-index worker fell behind, and writes paid for it.</li>
      <li>Apply failures should be 0. A write is safe on disk once it returns. An apply failure means it did not reach
        memory, so reads do not see it until the server restarts and replays it from the WAL.</li>
      <li>Hover any label to see what it counts. For the space the data takes on disk, see the
        ${adminTabLink('storage', 'Storage')} tab.</li>
    </ul>`);
}

function guideField() {
  return tabGuide(`
    <p><b>What this tab is.</b> A <b>field index</b> lists, for each value of one document field, the documents that hold
      that value. A query with a filter, such as <code>topic = "tax"</code>, reads the index instead of every document.
      This tab shows the field indexes of every store, or of the store selected in the sidebar.</p>
    <p><b>How a field index stays up to date.</b> A write does not change the index itself. It queues the change, and a
      background worker applies the queue a moment later. So for a short time a query can miss a write that has already
      returned. About every two seconds a <b>checkpoint</b> saves each index to disk. After a crash, each index replays
      the WAL from its last checkpoint.</p>
    <ul>
      <li><b>Active index builds.</b> New indexes being filled with the documents that existed before the index was
        added.</li>
      <li><b>Field index updates.</b> Changes waiting for the worker, and how long the oldest has waited.</li>
      <li><b>Field index health.</b> Whether each index holds every document. A <i>degraded</i> index is missing some
        updates. Repair it here.</li>
      <li><b>Field index waste.</b> Disk space held by old copies of index data. A checkpoint compacts a field once its
        waste passes the threshold.</li>
      <li><b>Field index operations.</b> Actions for one store: reindex one document's field, rebuild every index, or drop
        them all.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li>Pending changes should stay near 0. If they keep growing, the worker cannot keep up, and queries fall further
        behind writes. If "applied by writers" rises, the queue reached its limit and writers are applying it
        themselves, which slows them down.</li>
      <li>A degraded index still answers queries, but the results can be incomplete. The query response names it under
        <code>degraded_fields</code>. Repair it, or rebuild every index of the store.</li>
      <li>Building, rebuilding and dropping indexes run as jobs in the background. Follow them on the
        ${adminTabLink('lifecycle', 'Lifecycle')} tab.</li>
      <li>Semantic-search indexes are separate: see the ${adminTabLink('vector', 'Vector Indexes')} tab.</li>
    </ul>`);
}

function guideVectorLanding() {
  return tabGuide(`
    <p><b>What this tab is.</b> Semantic search finds documents by meaning rather than by exact words. The embedding
      service turns text into <b>embeddings</b> (lists of numbers), and each store with semantic search keeps them in its
      <b>vector index</b>. This page lists every such store. Select one in the sidebar to see it in detail.</p>
    <p><b>How documents get into the vector index.</b> A write stores the document and adds it to the <b>embedding
      queue</b>. A background worker sends queued documents to the embedding service and stores what comes back. A new
      document is found by semantic search only once the worker has embedded it. Each document is split into overlapping
      <b>chunks</b> of a few sentences, and each chunk is stored as a short <b>code</b> in the <b>posting</b> (a group of
      nearby chunks) whose centre is closest to it. A search reads the postings closest to the query, then re-ranks the
      best candidates.</p>
    <ul>
      <li><b>Indexed.</b> About how much of the store has been embedded.</li>
      <li><b>Queue.</b> Documents waiting to be embedded (pending), and entries that failed every retry (exhausted).</li>
      <li><b>Corrupt skipped.</b> Stored entries a search could not read and skipped.</li>
      <li><b>Rebuild.</b> Whether rebuilding the store's postings might help its searches.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li>Exhausted entries are documents that are not searchable. Fix the embedding service, then use Retry Failed on
        the store's Overview sub-tab.</li>
      <li>Corrupt skipped should be 0. Otherwise some documents are missing from results: re-embed the store with
        Reindex All on its Overview sub-tab.</li>
      <li>Semantic search needs the embedding service. If the service is down, writes still succeed and wait in the
        queue. A search needs the service to embed its query, unless the same query was searched recently.</li>
      <li>Field (attribute) indexes are separate: see the ${adminTabLink('field', 'Field Indexes')} tab.</li>
    </ul>`);
}

function guideLifecycle() {
  return tabGuide(`
    <p><b>What this tab is.</b> The work the server is doing on your stores in the background, and a record of what it
      has done. Creating or dropping a store, and building, rebuilding or dropping an index, all run in the background:
      the request returns at once, and the work carries on as a <b>job</b>.</p>
    <p><b>Store states.</b> A store is <code>creating</code> while it is set up, then <code>created</code>. While an index
      job runs it is in <code>index_maintenance</code>: it still answers requests, but it cannot be dropped. When it is
      dropped it is <code>deleting</code>, and it refuses every request until it is gone.</p>
    <ul>
      <li><b>Index jobs.</b> With a store selected, its jobs, running and ended, with a Cancel button. With no store
        selected, the jobs running on every store.</li>
      <li><b>Lifecycle audit log.</b> Every store creation and drop, every job's start, cancel and end, the work a
        restart picked up, and anything the server gave up on, newest first.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li>A restart picks up every unfinished job and carries on, so a crash does not leave a job half done.</li>
      <li>Building a field index, enabling semantic search, a vector reindex and a partition rebuild can be cancelled.
        Rebuilding every field index, dropping a field index and turning semantic search off cannot. A cancel stops the
        job at its next step. What happens to the work already done depends on the job: hover the job to see.</li>
      <li>A store marked "setup failed" or "drop failed" failed every retry. The server leaves it until it restarts. A
        store whose setup failed can be deleted.</li>
    </ul>`);
}

function guideMaintenance() {
  return tabGuide(`
    <p><b>What this tab is.</b> Housekeeping actions for the whole server, not just the store selected in the sidebar.
      The background workers already run each of them on a schedule. Use these buttons to run one now.</p>
    <p><b>When to use them.</b> Normally you do not need to. They help when you want a result straight away, for
      example:</p>
    <ul>
      <li>after deleting or overwriting a lot of data, run value-log GC to get the space back now.</li>
      <li>before reading the ${adminTabLink('storage', 'Storage')} tab's numbers, run LSM compaction and WAL GC so that
        they reflect a settled state.</li>
    </ul>
    <p><b>Notes.</b></p>
    <ul>
      <li>Each action does extra disk work while it runs, so prefer a quiet time on a busy server.</li>
      <li>Clearing the query cache cannot be undone. Searches then embed their queries again, so the first ones are
        slower, and recall checks have fewer real queries to sample until the cache fills again.</li>
    </ul>`);
}

// ── Vector Indexes sub-tabs (one store) ──────────────────────────────────────
// The Rebuild and Code metrics sub-tabs carry their own cards.

function guideVopsOverview() {
  return tabGuide(`
    <p><b>What this tab is.</b> This store's vector index at a glance: its embedding queue, how much of the store is
      indexed, stored entries that could not be read, and the actions you can run on it.</p>
    <ul>
      <li><b>Embedding queue.</b> Documents waiting for the embedding worker (pending), and entries that failed every
        retry (exhausted).</li>
      <li><b>Indexing.</b> About how much of the store has been embedded.</li>
      <li><b>Corruption.</b> Stored entries a search could not read and skipped, since the server started.</li>
      <li><b>Actions.</b> Reindex one document, reindex every document, retry failed entries, or drop the vector index.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li><b>Reindex All</b> embeds every document again. It calls the embedding service for each one, so it takes a
        while; the queue shows its progress. It rewrites every code, which repairs corrupt entries and brings centre
        drift back close to 0 (see ${vopsTabLink('codes', 'Code metrics')}).</li>
      <li><b>Retry Failed</b> puts exhausted entries back in the queue. Use it once the embedding service works
        again.</li>
      <li><b>Drop Vector Index</b> turns semantic search off and deletes the store's vector data. The documents stay.
        Turning semantic search on again starts the index from scratch.</li>
      <li>The rebuild line says whether rebuilding the postings might help. The ${vopsTabLink('decision', 'Rebuild')} tab
        explains why.</li>
    </ul>`);
}

function guideVopsPartition() {
  return tabGuide(`
    <p><b>What this tab is.</b> How the store's chunks are divided into <b>postings</b>. A posting is a group of nearby
      chunks around a <b>centre</b>. A search reads the postings whose centres are closest to the query, so the shape of
      the partition decides how much a search reads and what it can find.</p>
    <p><b>How postings change.</b> A store starts with a single posting. Maintenance keeps posting sizes within a range.
      A posting above the <i>split limit</i> is split in two, and chunks nearby are moved to whichever posting is now
      closest. A posting at or below the <i>merge limit</i> is merged into a neighbour. A rebuild
      (${vopsTabLink('decision', 'Rebuild')} tab) redraws all the postings at once.</p>
    <ul>
      <li><b>Size and shape.</b> How many postings, chunks and centres the store has, and how big its postings are.</li>
      <li><b>Maintenance since load.</b> Splits, merges and chunk moves since the partition was loaded, which happens
        when the server starts or the store is first used.</li>
      <li><b>Health.</b> Signs that something needs attention.</li>
      <li><b>Last rebuild.</b> The last rebuild of this store since the server started.</li>
      <li><b>Posting size distribution.</b> Every live posting by size, with the merge limit, target and split limit
        marked.</li>
    </ul>
    <p><b>Notes: what to watch, and what to do.</b></p>
    <ul>
      <li>Unfinished operations should be 0 on a running server. A crash can interrupt a split or merge; the server
        finishes it when it starts.</li>
      <li>Chunk moves are the write cost of keeping the postings in shape.</li>
      <li>In a healthy partition most postings sit between the merge limit and the split limit. A posting above the split
        limit is about to be split.</li>
      <li>For each posting, see ${vopsTabLink('postings', 'Postings')}. For the centres, see
        ${vopsTabLink('centres', 'Centres')}.</li>
    </ul>`);
}

function guideVopsPostings() {
  return tabGuide(`
    <p><b>What this tab is.</b> Every posting of the store, one row each, a page at a time: its state, its centre, the
      posting it was split from, how it was created, and how many entries and chunks it holds.</p>
    <p><b>Posting states.</b> An <code>active</code> posting is searched and takes new chunks. A <code>draining</code>
      posting is being emptied by a split, a merge or a rebuild. A <code>retired</code> posting is empty and is never
      searched. It is kept as a small record so that the history of splits stays complete.</p>
    <p><b>Notes.</b></p>
    <ul>
      <li>The size bar is full at the split limit. A posting over it is about to be split.</li>
      <li>With code metrics turned on, each row also shows its foreign share and centre drift. Those values come from the
        store's last code-metrics pass; ${vopsTabLink('codes', 'Code metrics')} explains them. Sorting by drift uses that
        pass too.</li>
      <li>An entry is one document in one posting: a document whose chunks sit in three postings counts once in each.</li>
    </ul>`);
}

function guideVopsCentres() {
  return tabGuide(`
    <p><b>What this tab is.</b> Every centre the store has stored. A centre is the middle point of a posting. Each
      chunk's code is written against one centre, and it keeps that centre even when the chunk moves to another posting.
      So a centre can still be in use after its own posting is retired. Only the centres' details are shown here, never
      the centre vectors themselves.</p>
    <ul>
      <li><b>State and posting.</b> The posting that uses the centre for new chunks, and its state. <code>none</code>
        means no posting names it any more.</li>
      <li><b>Norm.</b> The centre's length. 0 is the <i>zero centre</i> of the store's first posting.</li>
      <li><b>Codes and held in postings</b> (with code counts on). How many codes still refer to the centre, and which
        live postings those codes are in.</li>
    </ul>
    <p><b>Notes.</b></p>
    <ul>
      <li>Centres are kept even when no code refers to them any more. Each takes a few kilobytes of memory, so this only
        matters for a store with a lot of deleting and re-adding.</li>
      <li>A centre with no codes and no posting is unused. Re-embedding the store (Reindex All on the
        ${vopsTabLink('overview', 'Overview')} sub-tab) leaves more of the old centres unused.</li>
    </ul>`);
}

function guideVopsTrace() {
  return tabGuide(`
    <p><b>What this tab is.</b> One query's path through the store's postings. It shows the postings in the order a
      search reads them, closest first, with how many documents each holds and the best and worst first-pass score in
      it. It also runs the store's normal search for the same query and marks the documents that search returned.</p>
    <p><b>Terms.</b> A search scores in two passes. <b>Pass 1</b> scores every chunk code in the postings it reads, which
      is fast but approximate. <b>Pass 2</b> re-ranks the best Pass-1 candidates with a more precise whole-document code,
      averaged with the document's best chunk score when the store's <code>chunk_weight</code> is above 0.
      A search first reads its nearest <code>max_probes</code> postings. Under the <code>adaptive</code> probe strategy (the
      default) it reads the next-nearest in further waves when those hold too few candidates, up to
      <code>probe_ceiling</code>; under <code>fixed</code> it stops there.</p>
    <p><b>Notes: how to use it.</b></p>
    <ul>
      <li>Use it to see why a document is or is not found. If good matches sit in postings past the dotted line, the
        search did not read them for this query: raise <code>max_probes</code> on the
        ${vopsTabLink('settings', 'Settings')} sub-tab, or try a rebuild (${vopsTabLink('decision', 'Rebuild')}
        tab).</li>
      <li>The trace embeds its query as a search does, so it needs the embedding service unless the query was searched
        recently.</li>
    </ul>`);
}

function guideVopsHistory() {
  return tabGuide(`
    <p><b>What this tab is.</b> The recall checks and rebuilds run on this store, newest first. It lets you compare a
      check before a change with one after it. Code-metrics passes are recorded too; they are shown on the
      ${vopsTabLink('codes', 'Code metrics')} sub-tab.</p>
    <p><b>Notes.</b></p>
    <ul>
      <li>Records are written only when someone runs a check, a rebuild or a code-metrics pass. Nothing is recorded in the
        background.</li>
      <li>Δ@10 is the change in overlap@10 against the previous check that used the same seed, query source and
        max_probes. A rise of 1 point or more is shown as a gain.</li>
      <li>Records are kept for the server's <code>partition_history_ttl_secs</code> (30 days unless changed).</li>
    </ul>`);
}

function guideVopsSettings() {
  return tabGuide(`
    <p><b>What this tab is.</b> This store's vector-index settings, as saved in its schema. Values that differ from the
      server's default for new stores are highlighted.</p>
    <ul>
      <li><b>Fixed for the store's life.</b> The embedding model and dimension, how documents are cut into chunks
        (window and slide), and the Pass-1 code width. They are chosen when semantic search is turned on. Changing them
        would leave existing documents indexed the old way.</li>
      <li><b>Search defaults.</b> <code>max_probes</code> (postings a search reads first), <code>min_probes</code>,
        <code>first_pass_top_k</code> (candidates Pass 1 hands to Pass 2), <code>top_k</code> (results returned),
        <code>probe_strategy</code> (<code>adaptive</code>: read on past <code>max_probes</code> when those postings hold
        too few candidates; <code>fixed</code>: stop there), <code>probe_ceiling</code> (the most postings an adaptive
        search reads), <code>filter_strategy</code> (how a filtered search applies its predicate: <code>auto</code>,
        <code>exact</code> or <code>inline</code>) and <code>chunk_weight</code> (how much of a result's final score comes
        from its best-matching chunk, 0 to 1). A search request can override each one.</li>
      <li><b>Partition maintenance.</b> The target posting size, and the rules for splitting and merging postings.</li>
    </ul>
    <p><b>Notes.</b></p>
    <ul>
      <li>A higher <code>max_probes</code> reads more postings per search: results come closer to a full read, and
        searches take longer. To see the effect before you change it, run a recall check with a Max probes override on
        the ${vopsTabLink('decision', 'Rebuild')} tab.</li>
      <li><code>chunk_weight</code> 0 ranks by the whole document alone. A value around 0.5 can help when documents are long
        and one passage is what makes them relevant, such as one job in a profile. On other collections it can make
        ranking worse, so compare results on your own data. A recall check cannot tell you: it measures what a search
        misses, not how well results are ranked.</li>
    </ul>`);
}

/** The guide for each Vector Indexes sub-tab that has no card of its own. */
const VOPS_GUIDES = {
  overview: guideVopsOverview,
  partition: guideVopsPartition,
  postings: guideVopsPostings,
  centres: guideVopsCentres,
  trace: guideVopsTrace,
  history: guideVopsHistory,
  settings: guideVopsSettings,
};
