-- Turn 5, SQL lab 3 of 6: functions, a view and a materialized view. Part 2 adds a similarity cut-off for vectors. Safe to run twice.
--
-- Needs filings_lab.sql first. Everything is built in the schema lab; no percent sign in this file.
-- Part 1 needs no pgvector. Part 2 starts at the line "from here on: needs pgvector" and needs the vector type, which is already on in your
-- Supabase project (Database, Extensions, vector) and which your own Windows Postgres does not have.
-- Run each numbered exercise one at a time: highlight it and press Run.

do $$
begin
  if to_regclass('lab.pieces') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces is not there yet.';
  end if;
end
$$;

-- ===== Part 1: functions without vectors

-- 1. A SQL function: one place that decides how a citation is written. IMMUTABLE tells Postgres the same input always gives the same output.
create or replace function lab.cite(doc text, page integer)
returns text
language sql immutable
as $$ select '[' || doc || ', page ' || page || ']' $$;

select lab.cite(f.doc, p.page) as citation
from lab.pieces p
join lab.filings f on f.id = p.filing_id
order by f.doc, p.page
limit 3;

-- 2. A SQL function that returns a table, with a default for its argument: the n companies with the most pieces
create or replace function lab.top_companies(n integer default 5)
returns table (company text, filings bigint, pieces bigint)
language sql stable
as $$
  select c.name, count(distinct f.id), count(*)
  from lab.companies c
  join lab.filings f on f.company_id = c.id
  join lab.pieces p on p.filing_id = f.id
  group by c.name
  order by count(*) desc, c.name
  limit n
$$;

select * from lab.top_companies(3);

-- 3. A plpgsql function: it can decide and it can stop with a plain message. This one reads a whole page the way the bot's page reader does.
create or replace function lab.page_text(wanted_doc text, wanted_page integer)
returns text
language plpgsql stable
as $$
declare
  found_text text;
begin
  select string_agg(p.text, ' ' order by p.piece) into found_text
  from lab.pieces p
  join lab.filings f on f.id = p.filing_id
  where f.doc = wanted_doc and p.page = wanted_page;
  if found_text is null then
    raise exception using message = 'no page ' || wanted_page || ' in the filing ' || wanted_doc, errcode = 'no_data_found';
  end if;
  return found_text;
end
$$;

select length(lab.page_text(f.doc, p.page)) as characters_on_the_page
from lab.pieces p
join lab.filings f on f.id = p.filing_id
order by f.doc, p.page
limit 1;

-- 4. A function that cannot fail: text goes in, JSON comes out, or null when the text is not JSON (the jsonb lab uses it)
create or replace function lab.try_jsonb(value text)
returns jsonb
language plpgsql immutable
as $$
begin
  return value::jsonb;
exception when others then
  return null;
end
$$;

select lab.try_jsonb('{"doc": "3M_2018_10K", "page": 60}') as good_json, lab.try_jsonb('not json at all') as not_json;

-- 5. A view is a saved query. The 11 views of your SQL report work the same way.
create or replace view lab.filing_overview as
select c.name as company, f.doc, f.year, f.type, f.access,
       count(p.point_id) as pieces, coalesce(max(p.page), 0) as last_page
from lab.filings f
join lab.companies c on c.id = f.company_id
left join lab.pieces p on p.filing_id = f.id
group by c.name, f.doc, f.year, f.type, f.access;

select * from lab.filing_overview order by pieces desc, doc limit 5;

-- 6. A materialized view stores the result, so reading it is fast, and REFRESH brings it up to date again
drop materialized view if exists lab.company_totals;
create materialized view lab.company_totals as
select company, count(*) as filings, sum(pieces) as pieces
from lab.filing_overview
group by company;

create unique index lab_company_totals_idx on lab.company_totals (company);
refresh materialized view concurrently lab.company_totals;

select * from lab.company_totals order by pieces desc, company limit 5;

-- 7. See what you built: the functions and the views of the schema lab, read from the catalog
select p.proname as name, pg_get_function_arguments(p.oid) as arguments, p.provolatile as volatility
from pg_proc p
join pg_namespace n on n.oid = p.pronamespace
where n.nspname = 'lab'
order by p.proname;

-- ===== From here on: needs pgvector (the vector type). If the next line fails on your own computer, stop here: that is expected without pgvector.
create extension if not exists vector;

-- 8. A similarity cut-off. A nearest neighbour search always returns k pieces, even when none of them is any good.
--    With a cut-off the answer can be: nothing is close enough. That is the "I did not find it" of the bot, done in SQL.
--    1 - cosine distance is the cosine similarity: 1 means the same direction, 0 means unrelated.
create or replace function lab.similar_pieces(query vector, min_similarity double precision default 0.5, k integer default 5)
returns table (point_id text, doc text, page integer, similarity double precision)
language sql stable
as $$
  select c.point_id, c.doc, c.page, 1 - (c.embedding <=> query) as similarity
  from filing_chunks c
  where 1 - (c.embedding <=> query) >= min_similarity
  order by c.embedding <=> query, c.point_id
  limit k
$$;

-- 9. Use it. The stand-in for a question is the vector of one stored piece (as in python -m evals.pg_lab), so no embedding model is needed.
--    The piece finds itself first with similarity 1.
select s.point_id, s.doc, s.page, round(s.similarity::numeric, 4) as similarity
from lab.similar_pieces((select embedding from filing_chunks order by point_id limit 1), 0.6, 5) s;

-- 10. How many pieces pass each cut-off level for that stand-in question? Pick the level where the answers stop being good.
with q as (select embedding from filing_chunks order by point_id limit 1)
select levels.level, (select count(*) from filing_chunks c cross join q where 1 - (c.embedding <=> q.embedding) >= levels.level) as pieces_above
from (values (0.9), (0.8), (0.7), (0.6), (0.5)) as levels(level)
order by levels.level desc;
