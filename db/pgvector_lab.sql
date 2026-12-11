-- Turn 3: the pgvector lab, to paste into the Supabase SQL Editor (or psql), one part at a time. Safe to run twice.
--
-- It replaces cell 6 of the old basics.sql. There, lines 385, 386 and 388 were cut off, the HNSW index was built for cosine, the IVFFlat
-- index was built for L2, and the test query used cosine, so the IVFFlat index could never be used. The rule that fixes it:
--     the operator class of the index must match the operator of the query
--     vector_cosine_ops with <=> (cosine distance)    vector_l2_ops with <-> (L2 distance)    vector_ip_ops with <#> (negative inner product)
--
-- The table filing_chunks is filled by  python -m db.pgvector copy --yes  (the 11,164 pieces of the Qdrant collection, with their vectors).
-- python -m db.pgvector selftest  proves parts 3, 4 and 5 below on temporary objects, so nothing is left in your database.
-- python -m evals.pg_lab --run    measures eight ways to search (parts 4 and 5 with numbers).
-- No percent sign in this file: the database driver reads it as a marker.

-- ===== Part 1: the extension and the table (the same text as create_table_sql in db\pgvector.py; copy --yes makes it too)
create extension if not exists vector;

create table if not exists filing_chunks (
  point_id   text primary key,
  doc        text not null default '',
  company    text not null default '',
  year       integer not null default 0,
  period     text not null default '',
  type       text not null default '',
  page       integer not null default 0,
  piece      integer not null default 0,
  text       text not null default '',
  source     text not null default '',
  access     text not null default '',
  embedding  vector(384) not null,
  copied_at  timestamptz not null default now()
);

-- The two public API logins of Supabase must not read the pieces. A table with this switch on and no policy shows nothing to any other login.
do $$
declare who text;
begin
  alter table filing_chunks enable row level security;
  foreach who in array array['anon', 'authenticated'] loop
    if exists (select 1 from pg_roles where rolname = who) then
      execute 'revoke all on filing_chunks from ' || quote_ident(who);
    end if;
  end loop;
end $$;

-- ===== Part 2: are the vectors really there? (old slip B: documents.embedding was empty, so the claim about stored 384-number vectors was not proved)
select count(*)                       as pieces,
       count(embedding)               as with_a_vector,
       min(vector_dims(embedding))    as numbers_in_the_smallest,
       max(vector_dims(embedding))    as numbers_in_the_largest
from filing_chunks;

-- ===== Part 3: the five pieces closest to one stored piece (cosine distance: 0 is the same piece, 1 is unrelated)
-- Old slip C: from Python, never pass a list. It reaches Postgres as a numeric array and the answer is "operator does not exist: vector <=> numeric[]".
-- Pass the vector as text like [0.1,0.2] and cast it to vector (db\pgvector.py does that). Here the question vector comes from the table itself.
select point_id, doc, page, round((embedding <=> (select embedding from filing_chunks order by point_id limit 1))::numeric, 4) as cosine_distance
from filing_chunks
order by embedding <=> (select embedding from filing_chunks order by point_id limit 1)
limit 5;

-- ===== Part 4: an HNSW index, built for cosine like the query, and the plan that shows it is used
create index if not exists filing_chunks_hnsw_cos on filing_chunks using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);
analyze filing_chunks;

begin;
set local enable_seqscan = off;   -- on a small table the planner may prefer a plain scan, and it is right to; this switch makes it show the index
set local hnsw.ef_search = 40;    -- how many candidates the search keeps while it walks the graph (40 is the default): more finds more, slower
explain (analyze, buffers)
select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 5;
rollback;
-- Look for the line  Index Scan using filing_chunks_hnsw_cos.  A line  Seq Scan  means the index was not used.

-- ===== Part 5: an IVFFlat index, also built for cosine. IVFFlat learns its lists from the data, so build it after the copy.
-- lists: the number of records divided by 1000 (11,164 pieces: 11). probes: how many lists the search looks into (1 is the default).
drop index if exists filing_chunks_hnsw_cos;   -- so the planner has only one index to choose from
create index if not exists filing_chunks_ivfflat_cos on filing_chunks using ivfflat (embedding vector_cosine_ops) with (lists = 11);
analyze filing_chunks;

begin;
set local enable_seqscan = off;
set local ivfflat.probes = 3;
explain (analyze, buffers)
select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 5;
rollback;
-- Look for  Index Scan using filing_chunks_ivfflat_cos.
-- Old slip D, shown but not run: an IVFFlat index built with vector_l2_ops is not used by the cosine query above, even with enable_seqscan off.
--   create index filing_chunks_ivfflat_l2 on filing_chunks using ivfflat (embedding vector_l2_ops) with (lists = 11);
--   (the plan of the same explain shows  Seq Scan  and no index name; drop the L2 index again afterwards)

-- ===== Part 6: how many of the true five closest does the IVFFlat index find? Exact first (no index may be used), then the index with 1 probe.
begin;
set local enable_indexscan = off;
set local enable_bitmapscan = off;
create temp table exact_closest on commit drop as
select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 6;

set local enable_indexscan = on;
set local enable_seqscan = off;
set local ivfflat.probes = 1;
select count(*) as found_of_the_exact_six
from (select point_id from filing_chunks order by embedding <=> (select embedding from filing_chunks order by point_id limit 1) limit 6) approximate
join exact_closest using (point_id);
rollback;
-- With probes = 1 the number can be below 6. Raise ivfflat.probes (3, then 11 = all lists) and it climbs to 6, the cost being time.

-- ===== Part 7: clean up. Without an index every search is exact, which is right for 11,164 pieces and is what the app backend uses.
drop index if exists filing_chunks_hnsw_cos;
drop index if exists filing_chunks_ivfflat_cos;
