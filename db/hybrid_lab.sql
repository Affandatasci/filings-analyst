-- Turn 5, SQL lab 4 of 6: hybrid search in SQL. Words (full text search) and meaning (vectors) each give a ranked list, and
-- reciprocal rank fusion (RRF) joins the two lists into one. Safe to run twice.
--
-- Needs pgvector, filings_lab.sql and text_search_lab.sql (lab.pieces with its fts column). Everything is built in the schema lab; no percent sign here.
-- Honest note: your own Experiment 1 (results/experiments.md) found that mixing keyword search into the bot made it worse (39 right pages of 85
-- against 51 for meaning only). So this lab is a SQL lesson. It is not a reason to change the bot. Measure first, as you did.

do $$
begin
  if to_regclass('lab.pieces') is null
     or not exists (select 1 from information_schema.columns where table_schema = 'lab' and table_name = 'pieces' and column_name = 'fts') then
    raise exception 'Run db/filings_lab.sql and then db/text_search_lab.sql first: lab.pieces with its fts column is not there yet.';
  end if;
end
$$;

create extension if not exists vector;

-- ===== Part 1: the function (run this part in one go)
-- A score from words and a score from vectors are on different scales, but a place (1st, 2nd, 3rd) means the same in both lists.
-- RRF gives each piece 1 / (60 + place) from each list that holds it and adds the two. The constant 60 is the usual choice: the first places
-- count most, but one list alone cannot win with a place far down.
create or replace function lab.hybrid_search(qtext text, qvec vector, k integer default 5, rrf_constant integer default 60)
returns table (point_id text, doc text, page integer, text_rank integer, vector_rank integer, score double precision)
language sql stable
as $$
  with words as (
    select p.point_id, (row_number() over (order by ts_rank_cd(p.fts, q.query) desc, p.point_id))::integer as rnk
    from lab.pieces p
    cross join (select websearch_to_tsquery('english', qtext) as query) q
    where p.fts @@ q.query
    order by ts_rank_cd(p.fts, q.query) desc, p.point_id
    limit 20
  ),
  meaning as (
    select c.point_id, (row_number() over (order by c.embedding <=> qvec, c.point_id))::integer as rnk
    from filing_chunks c
    order by c.embedding <=> qvec, c.point_id
    limit 20
  ),
  fused as (
    select coalesce(w.point_id, m.point_id) as point_id,
           w.rnk as text_rank,
           m.rnk as vector_rank,
           coalesce(1.0 / (rrf_constant + w.rnk), 0) + coalesce(1.0 / (rrf_constant + m.rnk), 0) as score
    from words w
    full join meaning m on m.point_id = w.point_id
  )
  select f.point_id, fi.doc, p.page, f.text_rank, f.vector_rank, f.score::double precision
  from fused f
  join lab.pieces p on p.point_id = f.point_id
  join lab.filings fi on fi.id = p.filing_id
  order by f.score desc, f.point_id
  limit k
$$;

-- ===== Part 2: exercises. Each one stands alone, but run them in order the first time.

-- 1. Query vectors with RETURNING. Save a question together with its vector and get the new id back in the same statement.
--    In the bot the vector comes from the embedding model. Here the vector of the best matching piece stands in for the question.
drop table if exists lab.query_vectors;
create table lab.query_vectors (
  id         bigint generated always as identity primary key,
  asked_at   timestamptz not null default now(),
  question   text not null,
  embedding  vector(384) not null
);

insert into lab.query_vectors (question, embedding)
select 'capital expenditures', c.embedding
from lab.pieces p
join filing_chunks c on c.point_id = p.point_id
where p.fts @@ websearch_to_tsquery('english', 'capital expenditures')
order by ts_rank_cd(p.fts, websearch_to_tsquery('english', 'capital expenditures')) desc, p.point_id
limit 1
returning id, question;

-- 2. The meaning list alone: the five nearest pieces to the saved vector (cosine distance, the operator <=>)
select c.point_id, c.doc, c.page, round((1 - (c.embedding <=> q.embedding))::numeric, 4) as similarity
from filing_chunks c
cross join (select embedding from lab.query_vectors order by id desc limit 1) q
order by c.embedding <=> q.embedding, c.point_id
limit 5;

-- 3. The words list alone: the five best matches of the question text
select p.point_id, f.doc, p.page, round(ts_rank_cd(p.fts, websearch_to_tsquery('english', 'capital expenditures'))::numeric, 4) as score
from lab.pieces p
join lab.filings f on f.id = p.filing_id
where p.fts @@ websearch_to_tsquery('english', 'capital expenditures')
order by score desc, p.point_id
limit 5;

-- 4. Both lists fused. A piece that both lists found has both places and floats to the top.
select point_id, doc, page, text_rank, vector_rank, round(score::numeric, 5) as score
from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 5);

-- 5. Who contributed to the best ten? Found by both lists, by words only, or by meaning only.
with top_ten as (
  select * from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 10)
)
select count(*) filter (where text_rank is not null and vector_rank is not null) as found_by_both,
       count(*) filter (where text_rank is not null and vector_rank is null) as words_only,
       count(*) filter (where text_rank is null and vector_rank is not null) as meaning_only
from top_ten;

-- 6. The constant. With 1 the first places win clearly. With 1000 every place counts nearly the same, so a piece found by both lists wins.
select 1 as constant, point_id, round(score::numeric, 5) as score
from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 3, 1)
union all
select 1000, point_id, round(score::numeric, 5)
from lab.hybrid_search('capital expenditures', (select embedding from lab.query_vectors order by id desc limit 1), 3, 1000)
order by constant, score desc, point_id;
