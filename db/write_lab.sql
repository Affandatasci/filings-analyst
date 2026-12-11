-- Turn 5, SQL lab 6 of 6: writing data. INSERT with RETURNING, UPDATE, DELETE, upsert, constraints, a move between tables and a
-- transaction that is rolled back. Safe to run twice.
--
-- Needs filings_lab.sql first. It writes only into new tables of the schema lab (lab.piece_notes and the logs below), never into
-- your real tables. The notes are a small review log: "was this the right page for the question?". Same rules as the other labs: no percent sign here.
-- Part 1 builds the tables and runs the exercises in one go, in order. Every later exercise changes the notes, so run them in order the first time.
-- To start again: run this file again from the top (it drops its own tables first).

do $$
begin
  if to_regclass('lab.pieces') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces is not there yet.';
  end if;
end
$$;

-- ===== Part 1: the tables
drop table if exists lab.archived_notes;
drop table if exists lab.piece_notes;

-- A table with rules. REFERENCES ... ON DELETE CASCADE: when a piece goes, its notes go with it. CHECK and UNIQUE refuse bad records.
create table lab.piece_notes (
  id          bigint generated always as identity primary key,
  point_id    text not null references lab.pieces (point_id) on delete cascade,
  note        text not null check (length(note) between 3 and 200),
  kind        text not null default 'other' check (kind in ('wrong_page', 'good_page', 'other')),
  created_at  timestamptz not null default now(),
  unique (point_id, note)
);
create index lab_piece_notes_point_idx on lab.piece_notes (point_id);

create table lab.archived_notes (
  point_id     text not null,
  note         text not null,
  kind         text not null,
  archived_at  timestamptz not null default now()
);

-- ===== Part 2: nine exercises, in order

-- 1. INSERT ... RETURNING: the database makes the id and the time, and hands them back in the same statement (no second query)
insert into lab.piece_notes (point_id, note, kind)
select point_id, 'right page for the capex question', 'good_page'
from lab.pieces
order by point_id
limit 1
returning id, point_id, kind, created_at;

-- 2. Several records in one statement: INSERT ... SELECT. The kind is left out, so the default 'other' is used.
insert into lab.piece_notes (point_id, note)
select point_id, 'page looked wrong in the review'
from lab.pieces
order by point_id
limit 3 offset 1
returning id, point_id, kind;

-- 3. Upsert: INSERT ... ON CONFLICT. The same note on the same piece exists already, so the old record is updated instead of a second one being made.
insert into lab.piece_notes (point_id, note, kind)
select point_id, 'page looked wrong in the review', 'wrong_page'
from lab.pieces
order by point_id
limit 2 offset 1
on conflict (point_id, note) do update set kind = excluded.kind
returning id, point_id, kind;

-- 4. UPDATE ... FROM with RETURNING: change the records that match a join and see which ones changed
update lab.piece_notes n
set note = n.note || ' (checked)'
from lab.pieces p
where p.point_id = n.point_id and n.kind = 'wrong_page'
returning n.id, n.note;

-- 5. DELETE with a condition and RETURNING: remove the notes that were checked, and see what went (the text is searched with strpos, so no percent sign)
delete from lab.piece_notes
where strpos(note, '(checked)') > 0
returning id, kind;

-- 6. A move between tables in one statement: a data-modifying CTE. The DELETE returns what it removed, and the INSERT stores it in the archive.
with moved as (
  delete from lab.piece_notes
  where kind = 'good_page'
  returning point_id, note, kind
)
insert into lab.archived_notes (point_id, note, kind)
select point_id, note, kind from moved
returning point_id, kind;

-- 7. Constraints in your own table. The block tries three forbidden notes and writes the answer of the database into lab.write_log.
drop table if exists lab.write_log;
create table lab.write_log (step integer, tried text, answer text);

do $$
declare
  one_piece text;
begin
  select point_id into one_piece from lab.pieces order by point_id limit 1;
  begin
    insert into lab.piece_notes (point_id, note) values (one_piece, 'x');
    insert into lab.write_log values (1, 'a note of one character', 'it worked (not expected)');
  exception when check_violation then
    insert into lab.write_log values (1, 'a note of one character', 'refused: check violation');
  end;
  begin
    insert into lab.piece_notes (point_id, note, kind) values (one_piece, 'a fine note', 'maybe');
    insert into lab.write_log values (2, 'a kind that is not on the list', 'it worked (not expected)');
  exception when check_violation then
    insert into lab.write_log values (2, 'a kind that is not on the list', 'refused: check violation');
  end;
  begin
    insert into lab.piece_notes (point_id, note) values ('no_such_piece', 'a note for a piece that is not there');
    insert into lab.write_log values (3, 'a note for a piece that does not exist', 'it worked (not expected)');
  exception when foreign_key_violation then
    insert into lab.write_log values (3, 'a note for a piece that does not exist', 'refused: foreign key violation');
  end;
end
$$;

select step, tried, answer from lab.write_log order by step;

-- 8. A transaction you can undo, and a cascade. The block adds a note, deletes the piece (its notes go too, ON DELETE CASCADE), counts, and then
--    raises an error on purpose: everything inside the inner block is rolled back. The counts are kept in variables, which a rollback does not touch.
drop table if exists lab.rollback_log;
create table lab.rollback_log (step text, notes bigint, pieces bigint);

do $$
declare
  victim text;
  notes_before bigint;
  pieces_before bigint;
  notes_inside bigint;
  pieces_inside bigint;
begin
  select point_id into victim from lab.pieces order by point_id limit 1;
  insert into lab.piece_notes (point_id, note, kind) values (victim, 'a note that will vanish with its piece', 'other');
  select count(*) into notes_before from lab.piece_notes;
  select count(*) into pieces_before from lab.pieces;
  begin
    delete from lab.pieces where point_id = victim;
    select count(*) into notes_inside from lab.piece_notes;
    select count(*) into pieces_inside from lab.pieces;
    raise exception 'undo on purpose';
  exception when raise_exception then
    null;
  end;
  insert into lab.rollback_log values ('1 before', notes_before, pieces_before);
  insert into lab.rollback_log values ('2 inside the block', notes_inside, pieces_inside);
  insert into lab.rollback_log select '3 after the rollback', (select count(*) from lab.piece_notes), (select count(*) from lab.pieces);
end
$$;

select step, notes, pieces from lab.rollback_log order by step;

-- 9. TRUNCATE empties a table at once, and RESTART IDENTITY starts the ids again from 1. Then the first insert gets id 1 again.
truncate lab.piece_notes restart identity;

insert into lab.piece_notes (point_id, note)
select point_id, 'first note after the truncate'
from lab.pieces
order by point_id
limit 1
returning id;
