-- Turn 5, SQL lab 5 of 6: JSONB. The request log keeps the pages the bot cited as JSON (requests.citations). This lab counts them,
-- unpacks them, joins them to lab.filings and indexes them. Safe to run twice.
--
-- Needs filings_lab.sql and functions_lab.sql first (it uses lab.filings and the function lab.try_jsonb). It COPIES some columns of your request log
-- into lab.requests_copy and only reads the real table requests. The question and the answer text are not copied: only the counts and the citations.
-- Everything is built in the schema lab; no percent sign in this file.

do $$
begin
  if to_regclass('lab.filings') is null then
    raise exception 'Run db/filings_lab.sql first: lab.filings is not there yet.';
  end if;
  if to_regprocedure('lab.try_jsonb(text)') is null then
    raise exception 'Run db/functions_lab.sql first: the function lab.try_jsonb is not there yet.';
  end if;
end
$$;

-- ===== Part 1: the copy (run this part in one go)
drop table if exists lab.requests_copy;
create table lab.requests_copy as
select id, created_at, source, role, mode, found, cost_cents, blocked, citations, steps
from requests;
alter table lab.requests_copy add primary key (id);

-- jsonb_path_ops is the small and fast operator class for the question "does this JSON contain that JSON" (the operator @>)
create index lab_requests_citations_gin on lab.requests_copy using gin (citations jsonb_path_ops);
analyze lab.requests_copy;

select count(*) as requests_copied from lab.requests_copy;

-- ===== Part 2: nine exercises. Each one stands alone.
-- A citation looks like {"doc": "3M_2018_10K", "page": 60}, and citations is a JSON list of them.

-- 1. jsonb_array_length counts the items of a JSON list: how many citations does an answer have? (a blocked answer has none)
select case when jsonb_typeof(citations) = 'array' then jsonb_array_length(citations) else 0 end as citations_in_answer,
       count(*) as answers
from lab.requests_copy
group by 1
order by 1;

-- 2. Unnest: one record for each citation. jsonb_array_elements turns a JSON list into records, and ->> reads one field as text.
select c.item ->> 'doc' as doc,
       case when c.item ->> 'page' ~ '^[0-9]+$' then (c.item ->> 'page')::integer end as page,
       count(*) as times_cited
from lab.requests_copy r
cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
group by 1, 2
order by times_cited desc, doc, page
limit 10;

-- 3. Join JSON to real tables: which companies were cited most? The doc inside the JSON is the key into lab.filings.
select co.name as company, count(*) as times_cited
from lab.requests_copy r
cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
join lab.filings f on f.doc = c.item ->> 'doc'
join lab.companies co on co.id = f.company_id
group by co.name
order by times_cited desc, company
limit 10;

-- 4. Containment: the answers that cited one filing. The operator @> asks "does the JSON on the left hold the JSON on the right?"
--    Change the doc name to one that your own log cites (exercise 2 shows them).
select count(*) as answers_citing
from lab.requests_copy
where citations @> '[{"doc": "3M_2018_10K"}]'::jsonb;

-- 5. The same question with a plan: with the GIN index of part 1 Postgres can find the answers without reading every record.
--    On a small log it may still read everything, because that is cheaper.
explain
select count(*) from lab.requests_copy where citations @> '[{"doc": "3M_2018_10K"}]'::jsonb;

-- 6. Build JSON from the other direction: for each filing, the list of pages that answers cited, as one JSON list
select c.item ->> 'doc' as doc,
       jsonb_agg(distinct (c.item ->> 'page')::integer order by (c.item ->> 'page')::integer) as cited_pages,
       count(*) as times_cited
from lab.requests_copy r
cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
where c.item ->> 'page' ~ '^[0-9]+$'
group by 1
order by times_cited desc, doc
limit 5;

-- 7. A JSON path query (SQL/JSON, Postgres 12 and later): every doc named in the citations of the latest answers, as one list per answer
select r.id, jsonb_path_query_array(r.citations, '$[*].doc') as docs
from lab.requests_copy r
where jsonb_typeof(r.citations) = 'array' and jsonb_array_length(r.citations) > 0
order by r.id desc
limit 5;

-- 8. The agent steps are JSON too: how many tool steps does an answer take, plain mode against agent mode?
select mode,
       count(*) as answers,
       round(avg(case when jsonb_typeof(steps) = 'array' then jsonb_array_length(steps) else 0 end), 2) as average_steps
from lab.requests_copy
group by mode
order by mode;

-- 9. The safe cast from lab 3: text that should be JSON, turned into JSON, or into null when it is not (no error, so a query never stops halfway)
select lab.try_jsonb('[{"doc": "x", "page": 1}]') is not null as good_json_is_kept,
       lab.try_jsonb('[{"doc": ') is null as broken_json_gives_null;
