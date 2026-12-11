-- Turn 5, SQL lab 2 of 6: finding words in the pieces. ILIKE first, then full text search with a GIN index. Safe to run twice.
--
-- Needs filings_lab.sql first (it reads lab.pieces and lab.filings). Same rules as lab 1: everything is built in the schema lab, nothing else
-- is changed, and there is no percent sign in the file. A LIKE pattern needs a percent sign, so the pattern is built with chr(37), the
-- character with the number 37, which is the percent sign.
-- Run part 1 in one go. After that, every exercise stands alone.

-- ===== Part 1: check the first lab, then add the search column and its index (run this part in one go)
do $$
begin
  if to_regclass('lab.pieces') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces is not there yet.';
  end if;
end
$$;

-- What the database keeps of a text: the words in their stem form (expenditures becomes expenditur), without filler words like "the" and "were".
select to_tsvector('english', 'Capital expenditures were higher than the year before') as words_kept;

-- A generated column keeps the search form of each piece up to date by itself. The GIN index is a list of word, then the pieces that hold it.
alter table lab.pieces add column if not exists fts tsvector generated always as (to_tsvector('english', text)) stored;
create index if not exists lab_pieces_fts_idx on lab.pieces using gin (fts);
analyze lab.pieces;

-- ===== Part 2: ten exercises. Each one stands alone.

-- 1. ILIKE, the first thing everyone tries: pieces that contain a text, whatever the capital letters
select count(*) as pieces
from lab.pieces
where text ilike chr(37) || 'capital expenditure' || chr(37);

-- 2. Its plan. A Seq Scan means it read every piece. A normal index cannot help a pattern that starts with a percent sign.
explain
select count(*) from lab.pieces where text ilike chr(37) || 'capital expenditure' || chr(37);

-- 3. Full text search, as a person types it. websearch_to_tsquery understands quotes, the word or, and a minus sign. Both words must be there.
select count(*) as pieces
from lab.pieces
where fts @@ websearch_to_tsquery('english', 'capital expenditures');

-- 4. Rank the answers. ts_rank_cd scores higher when the words are close together and appear more often. The best five, with their place.
select f.doc, p.page, round(ts_rank_cd(p.fts, q.query)::numeric, 4) as score
from lab.pieces p
join lab.filings f on f.id = p.filing_id
cross join (select websearch_to_tsquery('english', 'capital expenditures') as query) q
where p.fts @@ q.query
order by score desc, f.doc, p.page
limit 5;

-- 5. Show where the words are. ts_headline cuts a short text around the match and puts << and >> around the matching words.
select f.doc, p.page,
       ts_headline('english', p.text, q.query, 'MaxWords=20, MinWords=10, StartSel=<<, StopSel=>>') as snippet
from lab.pieces p
join lab.filings f on f.id = p.filing_id
cross join (select websearch_to_tsquery('english', 'capital expenditures') as query) q
where p.fts @@ q.query
order by ts_rank_cd(p.fts, q.query) desc, f.doc, p.page
limit 3;

-- 6. The role filter in SQL, as in the bot: which access labels hold the matching pieces? A role may read only its own labels.
select f.access, count(*) as pieces
from lab.pieces p
join lab.filings f on f.id = p.filing_id
where p.fts @@ websearch_to_tsquery('english', 'capital expenditures')
group by f.access
order by pieces desc, f.access;

-- 7. A phrase and a distance. The operator <N> means exactly N places apart: <1> is a phrase (the same as phraseto_tsquery), <2> has one
--    word between them ("net operating income"). The sign & means both words, anywhere in the piece.
select (select count(*) from lab.pieces where fts @@ phraseto_tsquery('english', 'net income')) as exact_phrase,
       (select count(*) from lab.pieces where fts @@ to_tsquery('english', 'net <2> income')) as one_word_between,
       (select count(*) from lab.pieces where fts @@ to_tsquery('english', 'net & income')) as both_words_anywhere;

-- 8. Words that the database ignores: a question made only of filler words matches nothing (and gives a notice, not an error)
select count(*) as pieces
from lab.pieces
where fts @@ websearch_to_tsquery('english', 'the and of');

-- 9. Why ILIKE and full text search give different counts for one question
select (select count(*) from lab.pieces where text ilike chr(37) || 'capital expenditure' || chr(37)) as ilike_text,
       (select count(*) from lab.pieces where fts @@ phraseto_tsquery('english', 'capital expenditure')) as phrase_with_stems,
       (select count(*) from lab.pieces where fts @@ websearch_to_tsquery('english', 'capital expenditure')) as both_words;

-- 10. The plan with the index. On 11,164 pieces look for Bitmap Index Scan on lab_pieces_fts_idx. On a tiny table Postgres may still read everything.
explain
select count(*) from lab.pieces where fts @@ websearch_to_tsquery('english', 'capital expenditures');
