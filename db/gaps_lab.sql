-- Turn 12, SQL top-up: three gaps closed. Cross-sell (which services are bought together), month on month growth (lag, and the trap of an empty month) and
-- weighted text search (setweight: a match in the title counts more than a match in the text). Safe to run twice.
--
-- Needs filings_lab.sql first (gap 3 reads lab.pieces, lab.filings and lab.companies). Same rules as the six labs: everything is built in the schema lab, nothing
-- else is changed, and there is no percent sign in the file. A growth is shown as a ratio: 0.25 means up by 25 of 100, minus 0.5 means down by half.
-- Gaps 1 and 2 use a small made-up shop in lab.gap_orders: a freelancer who sold five services to eight clients in 2026. The numbers are made up so that every
-- answer can be worked out by hand (the tests do that). Gap 3 uses your own pieces. Exercise 5 also reads the real request log (read only).
-- Run part 1 in one go. After that, every exercise stands alone.

-- ===== Part 1: check the first lab, then build the two tables of this lab (run this part in one go)
do $$
begin
  if to_regclass('lab.pieces') is null or to_regclass('lab.filings') is null or to_regclass('lab.companies') is null then
    raise exception 'Run db/filings_lab.sql first: lab.pieces, lab.filings and lab.companies are not there yet.';
  end if;
end
$$;

-- The made-up shop: one record for each service in each order. An order can hold several services, and one client can order again later.
-- March 2026 has no order at all. That is on purpose: it is the trap of exercise 7.
drop table if exists lab.gap_orders;
create table lab.gap_orders (
  order_id    integer not null,
  client      text not null,
  ordered_on  date not null,
  product     text not null,
  amount      numeric(10, 2) not null check (amount > 0),
  primary key (order_id, product)
);

insert into lab.gap_orders (order_id, client, ordered_on, product, amount) values
  (1,  'client_a', date '2026-01-05', 'website',     1200),
  (1,  'client_a', date '2026-01-05', 'chatbot',      800),
  (2,  'client_b', date '2026-01-12', 'chatbot',      800),
  (3,  'client_c', date '2026-01-20', 'website',     1200),
  (3,  'client_c', date '2026-01-20', 'chatbot',      800),
  (3,  'client_c', date '2026-01-20', 'care_plan',    150),
  (4,  'client_a', date '2026-02-03', 'whatsapp',     600),
  (5,  'client_d', date '2026-02-10', 'website',     1200),
  (5,  'client_d', date '2026-02-10', 'whatsapp',     600),
  (6,  'client_e', date '2026-02-24', 'chatbot',      800),
  (6,  'client_e', date '2026-02-24', 'whatsapp',     600),
  (6,  'client_e', date '2026-02-24', 'email_agent',  500),
  (7,  'client_b', date '2026-04-02', 'whatsapp',     600),
  (7,  'client_b', date '2026-04-02', 'email_agent',  500),
  (8,  'client_f', date '2026-04-15', 'website',     1200),
  (8,  'client_f', date '2026-04-15', 'chatbot',      800),
  (8,  'client_f', date '2026-04-15', 'whatsapp',     600),
  (9,  'client_c', date '2026-04-28', 'care_plan',    150),
  (10, 'client_g', date '2026-05-06', 'chatbot',      800),
  (10, 'client_g', date '2026-05-06', 'whatsapp',     600),
  (10, 'client_g', date '2026-05-06', 'email_agent',  500),
  (10, 'client_g', date '2026-05-06', 'care_plan',    150),
  (11, 'client_d', date '2026-05-19', 'email_agent',  500),
  (12, 'client_h', date '2026-05-27', 'website',     1200),
  (12, 'client_h', date '2026-05-27', 'chatbot',      800);

-- The search form of each piece, with weights. setweight labels every word of a tsvector with A, B, C or D (D is the default and the lowest).
-- The title (company, year and type of the filing) gets A, the text of the piece gets D. The foreign key removes the search form when its piece is removed.
drop table if exists lab.gap_search;
create table lab.gap_search (
  point_id  text primary key references lab.pieces (point_id) on delete cascade,
  fts       tsvector not null
);

insert into lab.gap_search (point_id, fts)
select p.point_id,
       setweight(to_tsvector('english', c.name || ' ' || f.year::text || ' ' || f.type), 'A') || setweight(to_tsvector('english', p.text), 'D')
from lab.pieces p
join lab.filings f on f.id = p.filing_id
join lab.companies c on c.id = f.company_id;

create index lab_gap_search_fts_idx on lab.gap_search using gin (fts);
analyze lab.gap_search;

select (select count(*) from lab.gap_orders) as order_lines,
       (select count(distinct order_id) from lab.gap_orders) as orders,
       (select count(*) from lab.gap_search) as pieces_with_a_search_form;

-- ===== Part 2: fourteen exercises. Each one stands alone.

-- ----- Gap 1: cross-sell. Which services are bought together? (the shop: 12 orders, 25 order lines)

-- 1. Pairs. Join the table to itself on the order, and keep each pair once with a.product < b.product (without it every pair shows twice, and a service pairs with itself).
--    The pair of a and b is the same pair as b and a. A pair that no order holds (website and email_agent) is not in the result.
select a.product as product_a, b.product as product_b, count(*) as orders_with_both
from lab.gap_orders a
join lab.gap_orders b on b.order_id = a.order_id and a.product < b.product
group by a.product, b.product
order by orders_with_both desc, product_a, product_b;

-- 2. Is a pair frequent only because both services are popular? Three numbers for each pair.
--    confidence a to b: of the orders with a, how many also have b (a ratio from 0 to 1).
--    lift: how many times more often the two are bought together than by chance. Above 1 means together more than chance, below 1 means less.
--    The most frequent pair (website and chatbot) is not the one with the highest lift (email_agent and whatsapp).
with all_orders as (
  select count(distinct order_id) as n from lab.gap_orders
),
singles as (
  select product, count(*) as n from lab.gap_orders group by product
),
pairs as (
  select a.product as product_a, b.product as product_b, count(*) as n
  from lab.gap_orders a
  join lab.gap_orders b on b.order_id = a.order_id and a.product < b.product
  group by a.product, b.product
)
select p.product_a, p.product_b, p.n as orders_with_both,
       round(p.n::numeric / sa.n, 3) as confidence_a_to_b,
       round(p.n::numeric / sb.n, 3) as confidence_b_to_a,
       round(p.n::numeric * t.n / (sa.n * sb.n), 3) as lift
from pairs p
join singles sa on sa.product = p.product_a
join singles sb on sb.product = p.product_b
cross join all_orders t
order by lift desc, product_a, product_b;

-- 3. Clients who bought a website also bought: the other services, with the share of the website orders that hold them.
select b.product as also_bought, count(*) as orders,
       round(count(*)::numeric / (select count(*) from lab.gap_orders where product = 'website'), 3) as share_of_website_orders
from lab.gap_orders a
join lab.gap_orders b on b.order_id = a.order_id and b.product <> a.product
where a.product = 'website'
group by b.product
order by orders desc, also_bought;

-- 4. Who is the next sale? Clients who have a website but never bought the chatbot (over all their orders, not only the same order).
--    NOT EXISTS is the safe way to say "never". The same with a left join is: left join ... where the right side is null.
select distinct w.client
from lab.gap_orders w
where w.product = 'website'
  and not exists (select 1 from lab.gap_orders c where c.client = w.client and c.product = 'chatbot')
order by w.client;

-- 5. The same idea on your own bot: which two filings are cited together in one answer? This reads the real request log (read only), so the result depends on
--    your log and may be empty. A citation looks like {"doc": "3M_2018_10K", "page": 60}. The group by makes each filing count once for each answer.
with cited as (
  select r.id, c.item ->> 'doc' as doc
  from requests r
  cross join lateral jsonb_array_elements(case when jsonb_typeof(r.citations) = 'array' then r.citations else '[]'::jsonb end) as c(item)
  where c.item ->> 'doc' is not null
  group by r.id, c.item ->> 'doc'
)
select a.doc as doc_a, b.doc as doc_b, count(*) as answers_with_both
from cited a
join cited b on b.id = a.id and a.doc < b.doc
group by a.doc, b.doc
order by answers_with_both desc, doc_a, doc_b
limit 10;

-- ----- Gap 2: month on month growth. (the shop again: revenue is the sum of the amounts)

-- 6. Revenue and number of orders for each month. date_trunc cuts a date down to the first day of its month. March is missing: no order, no group.
select date_trunc('month', ordered_on::timestamp)::date as month,
       sum(amount) as revenue,
       count(distinct order_id) as orders
from lab.gap_orders
group by 1
order by 1;

-- 7. Growth with lag(). lag(revenue) is the revenue of the record before in the order given by the window. Growth = (this - before) / before.
--    THE TRAP: April sits right after February in this result, so lag compares April with February and the answer looks fine. It is wrong: the month before April is March.
--    nullif(x, 0) turns a zero into null, so a division by zero gives null and not an error.
with monthly as (
  select date_trunc('month', ordered_on::timestamp)::date as month, sum(amount) as revenue
  from lab.gap_orders
  group by 1
)
select month, revenue,
       lag(revenue) over w as month_before,
       round((revenue - lag(revenue) over w) / nullif(lag(revenue) over w, 0), 3) as growth
from monthly
window w as (order by month)
order by month;

-- 8. The trap fixed: make every month first, with generate_series, then join the revenue to it. A month without orders gets revenue 0 (coalesce).
--    Now April is compared with March (zero, so its growth is null) and March with February (down by the whole revenue: minus 1).
--    The running total comes from sum() over (order by month): every record adds itself to the ones before.
with months as (
  select generate_series(date_trunc('month', min(ordered_on)::timestamp), date_trunc('month', max(ordered_on)::timestamp), interval '1 month')::date as month
  from lab.gap_orders
),
monthly as (
  select date_trunc('month', ordered_on::timestamp)::date as month, sum(amount) as revenue
  from lab.gap_orders
  group by 1
),
filled as (
  select m.month, coalesce(r.revenue, 0) as revenue
  from months m
  left join monthly r on r.month = m.month
)
select month, revenue,
       lag(revenue) over w as month_before,
       round((revenue - lag(revenue) over w) / nullif(lag(revenue) over w, 0), 3) as growth,
       sum(revenue) over w as running_total
from filled
window w as (order by month)
order by month;

-- 9. Growth of each service, last month against the month before. A grid of every month and every service is made first (cross join), so a service that sold nothing
--    in a month shows 0. lag works inside each service because of partition by. The filter on the last month must come AFTER the window: where runs before
--    window functions, so a where on the month inside the same select would leave lag with nothing to look at. That is why the growth is made in a step of its own.
with months as (
  select generate_series(date_trunc('month', min(ordered_on)::timestamp), date_trunc('month', max(ordered_on)::timestamp), interval '1 month')::date as month
  from lab.gap_orders
),
products as (
  select distinct product from lab.gap_orders
),
monthly as (
  select date_trunc('month', ordered_on::timestamp)::date as month, product, sum(amount) as revenue
  from lab.gap_orders
  group by 1, 2
),
grid as (
  select m.month, p.product, coalesce(r.revenue, 0) as revenue
  from months m
  cross join products p
  left join monthly r on r.month = m.month and r.product = p.product
),
growth as (
  select month, product, revenue,
         lag(revenue) over (partition by product order by month) as month_before,
         round((revenue - lag(revenue) over (partition by product order by month)) / nullif(lag(revenue) over (partition by product order by month), 0), 2) as growth
  from grid
)
select product, month, revenue, month_before, growth
from growth
where month = (select max(month) from months)
order by product;

-- ----- Gap 3: weighted text search. A word in the title should count more than the same word in the text. (your own pieces)

-- 10. What setweight does. Every word keeps its place and gets a letter: the title words get A, the text words get D (no letter is printed for D).
select setweight(to_tsvector('english', 'Apple 2020 10K'), 'A') || setweight(to_tsvector('english', 'Services net sales increased'), 'D') as weighted_vector;

-- 11. A company name finds pieces whose text never says the name. The first number searches the text only. The second searches the weighted form of lab.gap_search,
--     where the title is part of the search form. On the real filings the second number is far larger: every piece of an Apple filing carries Apple in its title.
select (select count(*) from lab.pieces where to_tsvector('english', text) @@ websearch_to_tsquery('english', 'apple')) as text_only,
       (select count(*) from lab.gap_search where fts @@ websearch_to_tsquery('english', 'apple')) as with_the_title;

-- 12. The weights decide the order. Two made-up notes: note 1 has the words in its title and says little, note 2 has them only in its text and says them more often.
--     ts_rank_cd takes the weights as an array in the order D, C, B, A. {0.1, 0.2, 0.4, 1.0} is the default: A counts ten times more than D.
--     With flat weights {1.0, 1.0, 1.0, 1.0} the title counts no more than the text, and the note that says it more often can win.
with notes (id, title, body) as (
  values (1, 'Dividend policy', 'A short summary of the annual meeting.'),
         (2, 'Annual meeting', 'The board discussed the dividend policy, then the dividend date, then the dividend amount.')
),
vectors as (
  select id, title, setweight(to_tsvector('english', title), 'A') || setweight(to_tsvector('english', body), 'D') as fts
  from notes
)
select v.id, v.title,
       round(ts_rank_cd('{0.1, 0.2, 0.4, 1.0}'::float4[], v.fts, q.query)::numeric, 4) as weighted_rank,
       round(ts_rank_cd('{1.0, 1.0, 1.0, 1.0}'::float4[], v.fts, q.query)::numeric, 4) as flat_rank
from vectors v
cross join (select websearch_to_tsquery('english', 'dividend policy') as query) q
where v.fts @@ q.query
order by weighted_rank desc, v.id;

-- 13. Your own pieces: the best five for a company name and a topic. The title weight lifts the pieces of that company.
select f.doc, p.page,
       round(ts_rank_cd('{0.1, 0.2, 0.4, 1.0}'::float4[], g.fts, q.query)::numeric, 4) as score
from lab.gap_search g
join lab.pieces p on p.point_id = g.point_id
join lab.filings f on f.id = p.filing_id
cross join (select websearch_to_tsquery('english', 'apple sales') as query) q
where g.fts @@ q.query
order by score desc, f.doc, p.page
limit 5;

-- 14. The plan. On 11,164 pieces look for Bitmap Index Scan on lab_gap_search_fts_idx. On a tiny table Postgres may still read everything.
explain
select count(*) from lab.gap_search where fts @@ websearch_to_tsquery('english', 'apple sales');
