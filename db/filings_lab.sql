-- Turn 5, SQL lab 1 of 6: your filings as three linked tables (companies, filings, pieces). Safe to run twice.
--
-- How to run it: Supabase, SQL Editor, New query, paste this whole file, press Run once (part 1 builds the tables). Then paste or highlight one
-- exercise at a time and press Run: the editor runs only the highlighted text and shows the result of the last statement. psql works too.
-- The editor may ask you to confirm because the file contains DROP. Every DROP and every write here starts with lab. : the file only builds
-- and changes its own schema called lab. Your real tables (requests, eval_runs, filing_chunks) and your practice schema are only read, never changed.
-- The order of the six labs: filings_lab, text_search_lab, functions_lab, hybrid_lab, jsonb_lab, write_lab (each one says what it needs first).
-- No percent sign and no character outside ASCII in this file: the database driver reads a percent sign as a marker.
-- Your numbers at the end of part 1 should be companies 27, filings 57, pieces 11164, the same as your practice schema.

-- ===== Part 1: build the three tables from filing_chunks (run this part in one go)
create schema if not exists lab;

drop table if exists lab.pieces cascade;
drop table if exists lab.filings cascade;
drop table if exists lab.companies cascade;

create table lab.companies (
  id    integer generated always as identity primary key,
  name  text not null unique
);

create table lab.filings (
  id          integer generated always as identity primary key,
  company_id  integer not null references lab.companies (id),
  doc         text not null unique,
  year        integer not null,
  period      text not null default '',
  type        text not null default '',
  access      text not null default ''
);

create table lab.pieces (
  point_id   text primary key,
  filing_id  integer not null references lab.filings (id),
  page       integer not null,
  piece      integer not null,
  text       text not null
);

-- A foreign key does not make an index by itself. These two make the joins below fast.
create index lab_filings_company_idx on lab.filings (company_id);
create index lab_pieces_filing_idx on lab.pieces (filing_id);

insert into lab.companies (name)
select distinct coalesce(nullif(company, ''), 'unknown')
from filing_chunks
order by 1;

insert into lab.filings (company_id, doc, year, period, type, access)
select c.id, f.doc, f.year, f.period, f.type, f.access
from (
  select doc,
         min(coalesce(nullif(company, ''), 'unknown')) as company,
         min(year) as year,
         min(period) as period,
         min(type) as type,
         min(access) as access
  from filing_chunks
  where doc <> ''
  group by doc
) as f
join lab.companies c on c.name = f.company
order by f.doc;

insert into lab.pieces (point_id, filing_id, page, piece, text)
select p.point_id, f.id, p.page, p.piece, p.text
from filing_chunks p
join lab.filings f on f.doc = p.doc;

analyze lab.companies;
analyze lab.filings;
analyze lab.pieces;

select (select count(*) from lab.companies) as companies,
       (select count(*) from lab.filings) as filings,
       (select count(*) from lab.pieces) as pieces;

-- ===== Part 2: ten exercises. Each one stands alone, so run them one at a time.

-- 1. Join and group by: how many pieces and filings does each company have? (three tables, two joins)
select c.name as company, count(distinct f.id) as filings, count(*) as pieces
from lab.companies c
join lab.filings f on f.company_id = c.id
join lab.pieces p on p.filing_id = f.id
group by c.name
order by pieces desc, company
limit 10;

-- 2. HAVING filters after the grouping (WHERE filters before it): companies that have filings in more than one year
select c.name as company, count(distinct f.year) as years, min(f.year) as first_year, max(f.year) as last_year
from lab.companies c
join lab.filings f on f.company_id = c.id
group by c.name
having count(distinct f.year) > 1
order by years desc, company;

-- 3. CASE turns a number into a label: the length of a piece in three bands
select case when length(text) < 800 then 'short'
            when length(text) < 1600 then 'medium'
            else 'long' end as band,
       count(*) as pieces
from lab.pieces
group by 1
order by 2 desc;

-- 4. An anti join: filings that have no piece (a left join that keeps only the empty side). The answer should be no record at all.
select f.doc
from lab.filings f
left join lab.pieces p on p.filing_id = f.id
where p.point_id is null;

-- 5. The same question with NOT EXISTS, usually the clearer way to say "has none"
select f.doc
from lab.filings f
where not exists (select 1 from lab.pieces p where p.filing_id = f.id);

-- 6. A window function keeps every record and adds a rank: each company's filings, ranked by their number of pieces
select company, doc, pieces, rank() over (partition by company order by pieces desc) as rank_in_company
from (
  select c.name as company, f.doc, count(*) as pieces
  from lab.companies c
  join lab.filings f on f.company_id = c.id
  join lab.pieces p on p.filing_id = f.id
  group by c.name, f.doc
) as per_filing
order by company, rank_in_company, doc
limit 20;

-- 7. A CTE (WITH) names a step, and a window over the whole result gives a running share: the biggest companies first
with per_company as (
  select c.name as company, count(*) as pieces
  from lab.companies c
  join lab.filings f on f.company_id = c.id
  join lab.pieces p on p.filing_id = f.id
  group by c.name
)
select company, pieces,
       round(100.0 * sum(pieces) over (order by pieces desc, company) / sum(pieces) over (), 1) as running_share
from per_company
order by pieces desc, company
limit 10;

-- 8. The five longest pieces and where they sit (page and filing): a join with ORDER BY and LIMIT
select f.doc, p.page, p.piece, length(p.text) as characters
from lab.pieces p
join lab.filings f on f.id = p.filing_id
order by characters desc, f.doc, p.page, p.piece
limit 5;

-- 9. Constraints say no. The block tries three forbidden things and writes the answer of the database into lab.lesson_log.
--    The first one is the error you saw on practice.companies: SQLSTATE 23503, a foreign key violation. The error is the lesson.
drop table if exists lab.lesson_log;
create table lab.lesson_log (step integer, tried text, answer text);

do $$
begin
  begin
    delete from lab.companies where id = (select min(id) from lab.companies);
    insert into lab.lesson_log values (1, 'delete a company that still has filings', 'it worked (not expected)');
  exception when foreign_key_violation then
    insert into lab.lesson_log values (1, 'delete a company that still has filings', 'refused: foreign key violation');
  end;
  begin
    insert into lab.companies (name) select name from lab.companies limit 1;
    insert into lab.lesson_log values (2, 'add a company name that exists already', 'it worked (not expected)');
  exception when unique_violation then
    insert into lab.lesson_log values (2, 'add a company name that exists already', 'refused: unique violation');
  end;
  begin
    insert into lab.filings (company_id, doc, year) values (null, 'no_company_doc', 2020);
    insert into lab.lesson_log values (3, 'add a filing without a company', 'it worked (not expected)');
  exception when not_null_violation then
    insert into lab.lesson_log values (3, 'add a filing without a company', 'refused: not null violation');
  end;
end
$$;

select step, tried, answer from lab.lesson_log order by step;

-- 10. The plan: how Postgres runs exercise 1. Read it from the inside out. Look for Hash Join, Seq Scan and Index Scan, and the times.
explain analyze
select c.name, count(*)
from lab.companies c
join lab.filings f on f.company_id = c.id
join lab.pieces p on p.filing_id = f.id
group by c.name;


