-- Turn 3: the SQL of your old practice files (data_analyst_sql.sql, 24 queries in 15 labelled sections), run on the real request log.
-- The old file used 10 made-up sales records, so it proved the syntax only. Here the same ideas run on the table requests, and
-- python -m db.practice saves every result as a file in results\sql_practice, so there is something to show and to check.
--
-- Rules for this file: one statement per query, each query starts with a line   -- query: name | title | what it teaches
-- Only counts, sums and averages come out. No question and no answer text. No percent sign anywhere (the database driver reads it as a marker).
-- Days are UTC days, like the 11 views.

-- query: p01_cost_by_mode | Computed columns and GROUP BY | cost and time per answer of the public page, by mode
select mode,
       count(*)                              as answers,
       round(sum(cost_cents), 5)             as total_cents,
       round(sum(cost_cents) / count(*), 5)  as cents_per_answer,
       max(seconds)                          as slowest_seconds
from requests
where source = 'app'
group by mode
order by mode;

-- query: p02_where_vs_having | WHERE against HAVING | WHERE keeps single records before the grouping, HAVING keeps whole groups after it
select role, count(*) as clean_answers
from requests
where no_citation = false and blocked = ''
group by role
having count(*) >= 2
order by clean_answers desc, role;

-- query: p03_join_role_share | JOIN with two subqueries in FROM | each role's part of all the cost (a fraction from 0 to 1)
select r.role, round(r.cents, 5) as cents, round(r.cents / t.total, 4) as share_of_cost
from (select role, sum(cost_cents) as cents from requests group by role) r
join (select sum(cost_cents) as total from requests) t on t.total > 0
order by r.cents desc, r.role;

-- query: p04_correlated_subquery | Correlated subquery | the answers that were slower than the average of their own mode
select r.mode, r.seconds
from requests r
where r.seconds > (select avg(x.seconds) from requests x where x.mode = r.mode)
order by r.seconds desc, r.mode;

-- query: p05_case_speed_bands | CASE WHEN | how many answers are fast, normal or slow
select case when seconds < 3 then '1 fast, under 3 seconds'
            when seconds < 8 then '2 normal, 3 to 8 seconds'
            else '3 slow, 8 seconds or more' end as band,
       count(*) as answers
from requests
group by 1
order by 1;

-- query: p06_null_handling | NULL handling | thumb is empty for an answer nobody rated: count, coalesce and avg treat the empty ones differently
select count(*)                                   as answers,
       count(thumb)                               as rated,
       count(*) - count(thumb)                    as unrated,
       coalesce(sum((thumb = -1)::int), 0)        as thumbs_down,
       round(avg(thumb), 3)                       as average_thumb_of_the_rated
from requests;

-- query: p07_rank_per_mode | RANK, DENSE_RANK and PARTITION BY | the 3 dearest answers of each mode, ties share a place
select mode, cost_cents, price_rank, dense_price_rank
from (select mode, cost_cents,
             rank()       over (partition by mode order by cost_cents desc) as price_rank,
             dense_rank() over (partition by mode order by cost_cents desc) as dense_price_rank
      from requests) ranked
where price_rank <= 3
order by mode, price_rank, cost_cents desc;

-- query: p08_running_total | Running total | the cost of each day and the total so far
select day, round(cents, 5) as cents, round(sum(cents) over (order by day), 5) as running_cents
from (select (created_at at time zone 'UTC')::date as day, sum(cost_cents) as cents from requests group by 1) d
order by day;

-- query: p09_moving_average | Moving average | the answers of a day averaged with the 2 days before it (days with no answers are not in the table)
select day, answers,
       round(avg(answers) over (order by day range between interval '2 days' preceding and current row), 2) as average_last_3_days
from (select (created_at at time zone 'UTC')::date as day, count(*) as answers from requests group by 1) d
order by day;

-- query: p10_lag_lead | LAG and LEAD | the seconds from one question of a visit to the next one of the same visit
select left(md5(session), 6) as visit,
       created_at,
       round(extract(epoch from created_at - lag(created_at) over (partition by session order by created_at))::numeric, 1) as seconds_since_previous,
       round(extract(epoch from lead(created_at) over (partition by session order by created_at) - created_at)::numeric, 1) as seconds_until_next
from requests
where session is not null
order by visit, created_at;

-- query: p11_ntile_percent_rank | NTILE, PERCENT_RANK and CUME_DIST | in which quarter of the speeds each answer is, and how far up the list it stands
select seconds,
       ntile(4) over (order by seconds)                             as quarter,
       round((percent_rank() over (order by seconds))::numeric, 3)  as percent_rank_fraction,
       round((cume_dist() over (order by seconds))::numeric, 3)     as cume_dist_fraction
from requests
order by seconds desc
limit 10;

-- query: p12_rfm_by_role | CTE and RFM scores | recency, frequency and money of each role, scored 1 to 3
with per_role as (
  select role, max(created_at) as last_seen, count(*) as answers, sum(cost_cents) as cents from requests group by role
)
select role,
       (last_seen at time zone 'UTC')::date as last_day,
       answers,
       round(cents, 5)                      as cents,
       ntile(3) over (order by last_seen)   as recency_score,
       ntile(3) over (order by answers)     as frequency_score,
       ntile(3) over (order by cents)       as money_score
from per_role
order by role;

-- query: p13_cohort_return | Cohort retention | roles grouped by the day they first asked, and how many of them came back on a later day
with first_day as (
  select role, min((created_at at time zone 'UTC')::date) as cohort_day from requests group by role
), days as (
  select distinct role, (created_at at time zone 'UTC')::date as day from requests
)
select f.cohort_day,
       count(distinct f.role)                                       as roles,
       count(distinct d.role) filter (where d.day > f.cohort_day)   as came_back_later
from first_day f
join days d on d.role = f.role
group by f.cohort_day
order by f.cohort_day;

-- query: p14_filter_pivot | FILTER pivot | the problems side by side, one line per mode
select mode,
       count(*)                                as answers,
       count(*) filter (where blocked <> '')   as blocked,
       count(*) filter (where pii_hidden)      as pii_hidden,
       count(*) filter (where injection)       as injection,
       count(*) filter (where no_citation)     as no_citation,
       count(*) filter (where thumb = -1)      as thumbs_down
from requests
group by mode
order by mode;

-- query: p15_funnel | Funnel | from every question down to the answers that were allowed, cited and liked
select step_no, step, answers
from (select 1 as step_no, 'asked' as step, count(*) as answers from requests
      union all select 2, 'not blocked', count(*) from requests where blocked = ''
      union all select 3, 'with a citation', count(*) from requests where blocked = '' and no_citation = false
      union all select 4, 'thumbs up', count(*) from requests where blocked = '' and no_citation = false and thumb = 1) funnel
order by step_no;

-- query: p16_date_spine | Recursive CTE | every day from the first to the last answer, with 0 for the days nobody asked
with recursive spine(day) as (
  select min((created_at at time zone 'UTC')::date) from requests
  union all
  select day + 1 from spine where day < (select max((created_at at time zone 'UTC')::date) from requests)
)
select s.day, count(r.id) as answers
from spine s
left join requests r on (r.created_at at time zone 'UTC')::date = s.day
group by s.day
order by s.day;
