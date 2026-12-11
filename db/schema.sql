-- Step 4.1: the two tables of the monitor. Run this once.
-- Supabase: open your project, SQL Editor, New query, paste all of this, press Run.
-- It is safe to run twice (every line says "if not exists").

create table if not exists requests (
  id            bigint generated always as identity primary key,
  created_at    timestamptz not null default now(),
  source        text not null default 'app',          -- app (the public page) or eval (a test run)
  session       text,                                  -- a random id for one visit, not a person
  role          text not null default 'guest',
  mode          text not null default 'plain',         -- plain or agent
  question      text,                                  -- after the input guard, personal data hidden
  answer        text,                                  -- after the output guard, never the raw reply
  citations     jsonb not null default '[]'::jsonb,    -- [{"doc": "...", "page": 60}]
  steps         jsonb not null default '[]'::jsonb,    -- the agent tool steps
  found         boolean,
  tokens_in     integer not null default 0,
  tokens_out    integer not null default 0,
  cost_cents    numeric(12,5) not null default 0,
  seconds       numeric(9,3) not null default 0,
  blocked       text not null default '',              -- why the answer was replaced, empty when not
  pii_hidden    boolean not null default false,        -- personal data was hidden from Claude
  injection     boolean not null default false,        -- an instruction was found inside a piece
  no_citation   boolean not null default false,        -- the bot said it found the answer but cited nothing
  thumb         smallint,                              -- 1 up, -1 down, empty when not rated
  review_note   text,                                  -- your note from the weekly review
  failure_type  text                                   -- your failure type from the weekly review
);

create index if not exists requests_created_idx on requests (created_at desc);
create index if not exists requests_thumb_idx on requests (thumb) where thumb is not null;

create table if not exists eval_runs (
  id          bigint generated always as identity primary key,
  created_at  timestamptz not null default now(),
  tag         text not null,
  split       text,
  partial     boolean not null default false,          -- true when only some questions were run
  questions   integer not null default 0,
  settings    jsonb not null default '{}'::jsonb,
  scores      jsonb not null default '{}'::jsonb,      -- {"correct": {"good": 61, "of": 75, "points": 81.3}, ...}
  cost_cents  numeric(12,5) not null default 0
);

create index if not exists eval_runs_created_idx on eval_runs (created_at desc);

-- Supabase may show a warning that these two tables are open. That is expected for this demo:
-- the app is the only user, and it talks to the tables from the server, not from the page.

-- ---------- Turn 1: what the search did. Run this block once in the Supabase SQL Editor. It is safe to run twice. ----------
alter table requests add column if not exists model          text;
alter table requests add column if not exists calls          integer not null default 0;
alter table requests add column if not exists search_seconds numeric(9,3) not null default 0;
alter table requests add column if not exists queries        jsonb not null default '[]'::jsonb;  -- the search lines that were used
alter table requests add column if not exists whole_pages    integer not null default 0;          -- pages sent whole to Claude
alter table requests add column if not exists pieces         integer not null default 0;          -- pieces sent to Claude
alter table requests add column if not exists search_problem text not null default '';            -- why a rewrite or a page read fell back
-- Supabase keeps a copy of the table shape. This line tells it to look again, so the new columns work at once.
notify pgrst, 'reload schema';

-- ---------- Turn 2: eleven views for the SQL report. Run this block once in the Supabase SQL Editor, after the Turn 1 block. ----------
-- It is safe to run twice (create or replace). The views only add up numbers: none of them shows a question or an answer.
-- Read them with  python -m db.sql_report  or with the SQL report page of the app (both need DATABASE_URL, see db/engine.py).
-- Days and weeks are UTC, and a week starts on Monday. Keep this block free of the percent sign: the database driver reads it as a marker.

do $$
begin
  if not exists (select 1 from information_schema.columns
                 where table_schema = current_schema() and table_name = 'requests' and column_name = 'search_problem') then
    raise exception 'Run the Turn 1 block above first. It adds the search columns that these views use.';
  end if;
end $$;

-- v_daily_requests: how many requests came in each day, by where they came from (app is the public page, eval a test run, proof a paid check), and how many were blocked.
-- The write test of the log (source check) is left out.
create or replace view v_daily_requests as
select (created_at at time zone 'utc')::date as day,
       source,
       count(*) as requests,
       count(*) filter (where blocked = '') as answered,
       count(*) filter (where blocked <> '') as blocked,
       round(sum(cost_cents), 4) as spend_cents
from requests
where source <> 'check'
group by 1, 2
order by 1 desc, 2;

-- v_cost_per_task: what one answered question costs, by day and mode (plain or agent). Only the public app, and only answers that were not blocked.
create or replace view v_cost_per_task as
select (created_at at time zone 'utc')::date as day,
       mode,
       count(*) as answers,
       round(avg(cost_cents), 5) as avg_cents,
       round(sum(cost_cents), 4) as total_cents,
       round(avg(tokens_in), 0) as avg_tokens_in,
       round(avg(tokens_out), 0) as avg_tokens_out,
       round(avg(calls), 2) as avg_calls
from requests
where source = 'app' and blocked = ''
group by 1, 2
order by 1 desc, 2;

-- v_latency_p95: how long answers take, by day and mode. p95 is the time that 19 answers out of 20 beat. It is the same rule as the Slowest 1 in 20 tile of the dashboard.
create or replace view v_latency_p95 as
select (created_at at time zone 'utc')::date as day,
       mode,
       count(*) as answers,
       percentile_disc(0.5) within group (order by seconds) as median_seconds,
       percentile_disc(0.95) within group (order by seconds) as p95_seconds,
       max(seconds) as max_seconds,
       round(avg(seconds), 3) as avg_seconds
from requests
where source = 'app' and blocked = ''
group by 1, 2
order by 1 desc, 2;

-- v_weekly_drift: week by week, how the live answers move. The three change columns are this week minus the previous week that had answers.
-- no_citation_per_100 and thumbs_down_per_100 are out of 100 answers (thumbs down out of 100 rated answers).
create or replace view v_weekly_drift as
with weeks as (
  select (date_trunc('week', created_at at time zone 'utc'))::date as week,
         count(*) as answers,
         round(100.0 * count(*) filter (where no_citation) / count(*), 1) as no_citation_per_100,
         round(100.0 * count(*) filter (where thumb = -1) / nullif(count(*) filter (where thumb is not null), 0), 1) as thumbs_down_per_100,
         round(avg(cost_cents), 5) as avg_cents,
         percentile_disc(0.95) within group (order by seconds) as p95_seconds
  from requests
  where source = 'app' and blocked = ''
  group by 1
)
select week, answers, no_citation_per_100, thumbs_down_per_100, avg_cents, p95_seconds,
       no_citation_per_100 - lag(no_citation_per_100) over (order by week) as no_citation_change,
       p95_seconds - lag(p95_seconds) over (order by week) as p95_change,
       avg_cents - lag(avg_cents) over (order by week) as avg_cents_change
from weeks
order by week desc;

-- v_block_reasons: why messages were blocked, week by week (the reason is a short code from the guards, never what the visitor typed).
create or replace view v_block_reasons as
select (date_trunc('week', created_at at time zone 'utc'))::date as week,
       left(blocked, 80) as reason,
       count(*) as blocked_requests
from requests
where source <> 'check' and blocked <> ''
group by 1, 2
order by 1 desc, 3 desc, 2;

-- v_search_health: what the search did each day: how often a rewrite or a page read fell back (search_problem), how many answers got no pieces at all, and the averages of pages, pieces, search lines and search time.
-- Only requests logged after turn 1 count here (they carry a model name, older ones have none).
create or replace view v_search_health as
select (created_at at time zone 'utc')::date as day,
       count(*) as answers,
       count(*) filter (where search_problem <> '') as with_problem,
       round(100.0 * count(*) filter (where search_problem <> '') / count(*), 1) as problem_per_100,
       count(*) filter (where pieces = 0) as no_pieces,
       round(avg(whole_pages), 2) as avg_whole_pages,
       round(avg(pieces), 2) as avg_pieces,
       round(avg(case when jsonb_typeof(queries) = 'array' then jsonb_array_length(queries) end), 2) as avg_search_lines,
       round(avg(search_seconds), 3) as avg_search_seconds
from requests
where source <> 'check' and blocked = '' and model is not null
group by 1
order by 1 desc;

-- v_role_usage: use by role since the start: requests, blocked, personal data hidden, instructions found inside a piece, and the average cost of an answer.
create or replace view v_role_usage as
select role,
       count(*) as requests,
       count(*) filter (where blocked = '') as answered,
       count(*) filter (where blocked <> '') as blocked,
       round(100.0 * count(*) filter (where blocked <> '') / count(*), 1) as blocked_per_100,
       count(*) filter (where pii_hidden) as pii_hidden,
       count(*) filter (where injection) as injection_found,
       round(avg(cost_cents) filter (where blocked = ''), 5) as avg_cents
from requests
where source <> 'check'
group by role
order by 2 desc, 1;

-- v_failure_types: requests that went wrong, by the failure type you wrote in the weekly review (python -m monitor.metrics --review).
-- A request nobody has looked at yet shows as (not written yet).
create or replace view v_failure_types as
select coalesce(nullif(failure_type, ''), '(not written yet)') as failure_type,
       count(*) as requests,
       count(*) filter (where thumb = -1) as thumbs_down,
       count(*) filter (where no_citation) as no_citation,
       count(*) filter (where blocked <> '') as blocked,
       (max(created_at) at time zone 'utc')::date as last_seen
from requests
where source <> 'check' and (failure_type is not null or thumb = -1 or no_citation or blocked <> '')
group by 1
order by 2 desc, 1;

-- v_eval_history: one line per eval run with its main score (the right-answers points, or the number-match points when the run has no judge) and what it cost.
create or replace view v_eval_history as
select id,
       (created_at at time zone 'utc')::date as day,
       tag,
       split,
       partial,
       questions,
       coalesce((scores -> 'correct' ->> 'points')::numeric, (scores -> 'number_match' ->> 'points')::numeric) as points,
       cost_cents
from eval_runs
order by created_at desc, id desc;

-- v_eval_drift: week by week, the average main score of the full runs (partial runs are left out), and the change against the previous week and against the first week.
create or replace view v_eval_drift as
with weeks as (
  select (date_trunc('week', day::timestamp))::date as week,
         count(*) as runs,
         round(avg(points), 1) as avg_points,
         max(points) as best_points,
         min(points) as worst_points
  from v_eval_history
  where not partial and points is not null
  group by 1
)
select week, runs, avg_points, best_points, worst_points,
       avg_points - lag(avg_points) over (order by week) as change_vs_previous_week,
       avg_points - first_value(avg_points) over (order by week) as change_vs_first_week
from weeks
order by week desc;

-- v_eval_cost: what each eval run cost, per question, and the running total of all runs so far (cents).
create or replace view v_eval_cost as
select id,
       (created_at at time zone 'utc')::date as day,
       tag,
       partial,
       questions,
       cost_cents,
       round(cost_cents / nullif(questions, 0), 5) as cents_per_question,
       round(sum(cost_cents) over (order by created_at, id), 4) as cumulative_cents
from eval_runs
order by created_at desc, id desc;

-- Keep the views away from the two public API logins of Supabase (anon and authenticated). The report connects with DATABASE_URL, not with the API keys.
do $$
declare
  one text;
  who text;
begin
  foreach one in array array['v_daily_requests', 'v_cost_per_task', 'v_latency_p95', 'v_weekly_drift', 'v_block_reasons', 'v_search_health',
                             'v_role_usage', 'v_failure_types', 'v_eval_history', 'v_eval_drift', 'v_eval_cost'] loop
    foreach who in array array['anon', 'authenticated'] loop
      if exists (select 1 from pg_roles where rolname = who) then
        execute 'revoke all on ' || quote_ident(one) || ' from ' || quote_ident(who);
      end if;
    end loop;
  end loop;
end $$;

-- Optional, and a good idea before DATABASE_URL goes into the public app: a login that can read only these eleven views.
-- If that login ever leaks, nobody can read the tables or change anything. To use it: remove the two dashes at the start of each line
-- between the two markers, replace the text in angle brackets with your own long password, run it, and put this login in DATABASE_URL.
-- optional-reader-start
-- create role report_reader login password '<choose a long password>';
-- grant usage on schema public to report_reader;
-- grant select on v_daily_requests, v_cost_per_task, v_latency_p95, v_weekly_drift, v_block_reasons, v_search_health, v_role_usage, v_failure_types, v_eval_history, v_eval_drift, v_eval_cost to report_reader;
-- optional-reader-end
