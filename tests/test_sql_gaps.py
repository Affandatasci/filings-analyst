"""Tests for turn 12: the SQL top-up (db\\gaps_lab.sql): cross-sell, month on month growth and weighted text search.

    python -m pytest -q tests\\test_sql_gaps.py

The first group reads the file and needs no database. The second needs a Postgres on this computer (TEST_DATABASE_URL) and is skipped, not failed, when it is switched off.
Every answer of the exercises is worked out again here in Python from the made-up orders, and compared with what Postgres says. The tests run inside a transaction
that is rolled back at the end, so nothing is left in the database.
"""
import itertools
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pg_helper as pgh  # noqa: E402
from pg_helper import needs_postgres  # noqa: E402

LAB = pgh.ROOT / "db"
NAME = "gaps_lab.sql"
REAL_TABLES = ("requests", "eval_runs", "filing_chunks")
WRITES = (
    r"insert\s+into\s+(\S+)", r"delete\s+from\s+(\S+)", r"(?<![\w.])update\s+(?!set\b)(\S+)", r"truncate(?:\s+table)?\s+(\S+)",
    r"drop\s+(?:table|view|materialized\s+view|function|index|schema|type)(?:\s+if\s+exists)?\s+(\S+)",
    r"alter\s+table(?:\s+if\s+exists)?(?:\s+only)?\s+(\S+)",
    r"create\s+(?:or\s+replace\s+)?(?:unlogged\s+)?(?:table|view|materialized\s+view|function)(?:\s+if\s+not\s+exists)?\s+(\S+)",
    r"create\s+(?:unique\s+)?index(?:\s+concurrently)?(?:\s+if\s+not\s+exists)?\s+\S+\s+on\s+(?:only\s+)?(\S+)",
    r"refresh\s+materialized\s+view(?:\s+concurrently)?\s+(\S+)", r"create\s+schema(?:\s+if\s+not\s+exists)?\s+(\S+)",
)

ORDERS = [  # order_id, client, ordered_on, product, amount: the made-up shop of the file, written out again on purpose
    (1, "client_a", date(2026, 1, 5), "website", 1200), (1, "client_a", date(2026, 1, 5), "chatbot", 800),
    (2, "client_b", date(2026, 1, 12), "chatbot", 800),
    (3, "client_c", date(2026, 1, 20), "website", 1200), (3, "client_c", date(2026, 1, 20), "chatbot", 800), (3, "client_c", date(2026, 1, 20), "care_plan", 150),
    (4, "client_a", date(2026, 2, 3), "whatsapp", 600),
    (5, "client_d", date(2026, 2, 10), "website", 1200), (5, "client_d", date(2026, 2, 10), "whatsapp", 600),
    (6, "client_e", date(2026, 2, 24), "chatbot", 800), (6, "client_e", date(2026, 2, 24), "whatsapp", 600), (6, "client_e", date(2026, 2, 24), "email_agent", 500),
    (7, "client_b", date(2026, 4, 2), "whatsapp", 600), (7, "client_b", date(2026, 4, 2), "email_agent", 500),
    (8, "client_f", date(2026, 4, 15), "website", 1200), (8, "client_f", date(2026, 4, 15), "chatbot", 800), (8, "client_f", date(2026, 4, 15), "whatsapp", 600),
    (9, "client_c", date(2026, 4, 28), "care_plan", 150),
    (10, "client_g", date(2026, 5, 6), "chatbot", 800), (10, "client_g", date(2026, 5, 6), "whatsapp", 600), (10, "client_g", date(2026, 5, 6), "email_agent", 500), (10, "client_g", date(2026, 5, 6), "care_plan", 150),
    (11, "client_d", date(2026, 5, 19), "email_agent", 500),
    (12, "client_h", date(2026, 5, 27), "website", 1200), (12, "client_h", date(2026, 5, 27), "chatbot", 800),
]


def text_of():
    return (LAB / NAME).read_text(encoding="utf-8")


def code_of():
    return "\n".join(line.split("--", 1)[0] for line in text_of().splitlines())


def write_targets():
    found = []
    code = code_of().lower()
    for pattern in WRITES:
        for match in re.finditer(pattern, code):
            found.append(re.split(r"[\s;(,]", match.group(1))[0])
    return found


def exercises():
    """{number: the SQL of the exercise}, read from the file: the comment lines are dropped, and the statement ends at its semicolon."""
    part_two = text_of().split("-- ===== Part 2")[1]
    pieces = re.split(r"\n-- (\d+)\. ", "\n" + part_two)
    found = {}
    for number, chunk in zip(pieces[1::2], pieces[2::2]):
        code = "\n".join(line.split("--", 1)[0] for line in chunk.splitlines()[1:])
        found[int(number)] = code.split(";")[0].strip()
    return found


# ---------- 1. no database: the file ----------

def test_the_head_of_the_file_says_what_it_is_that_it_is_safe_to_run_twice_and_what_it_needs_first():
    head = text_of().split("\n\n", 1)[0]
    assert head.startswith("-- Turn 12, SQL top-up:") and "Safe to run twice" in head and "filings_lab.sql" in head and "Needs" in head


def test_the_file_is_plain_ascii_with_no_percent_sign_and_no_triple_quote_and_no_short_word_for_a_line_of_a_table():
    text = text_of()
    assert chr(37) not in text, "the database driver reads a percent sign as a marker"
    assert all(ord(character) < 128 for character in text) and "'''" not in text
    assert not re.search(r"\brows?\b", text, re.IGNORECASE)


def test_every_statement_that_writes_or_drops_something_names_the_schema_lab_and_the_real_tables_are_never_changed():
    targets = write_targets()
    assert len(targets) >= 6
    for target in targets:
        assert target == "lab" or target.startswith("lab."), target
        assert not target.startswith(REAL_TABLES), target
    code = code_of().lower()
    assert not re.search(r"\b(grant|revoke|vacuum|copy|alter\s+system|(create|alter|drop)\s+role)\b", code)


def test_the_file_holds_the_lessons_it_promises_in_fourteen_exercises():
    text = text_of().lower()
    for word in ("a.product < b.product", "lift", "not exists", "date_trunc", "lag(revenue) over", "nullif", "generate_series", "coalesce", "cross join", "partition by",
                 "sum(revenue) over", "setweight", "ts_rank_cd", "using gin", "jsonb_array_elements", "on delete cascade", "websearch_to_tsquery", "window w as"):
        assert word in text, word
    assert sorted(exercises()) == list(range(1, 15))
    assert all(sql.lower().startswith(("select", "with", "explain")) for sql in exercises().values()), "an exercise only reads"


# ---------- 2. a real Postgres on this computer ----------

@pytest.fixture
def pg():
    with pgh.filings_transaction(with_log=True) as connection:
        connection.exec_driver_sql((LAB / "filings_lab.sql").read_text(encoding="utf-8"))
        connection.exec_driver_sql(text_of())
        yield connection


def run(connection, number):
    from sqlalchemy import text

    return [tuple(item) for item in connection.execute(text(exercises()[number])).all()]


@needs_postgres
def test_the_file_needs_the_first_lab_and_says_so_in_one_plain_sentence():
    with pgh.filings_transaction() as connection:
        with pytest.raises(Exception, match="Run db/filings_lab.sql first"):
            connection.exec_driver_sql(text_of())


@needs_postgres
def test_it_is_safe_to_run_twice_and_the_two_tables_are_what_the_file_says(pg):
    pg.exec_driver_sql(text_of())  # the second time
    made = pgh.fetch(pg, "select order_id, client, ordered_on, product, amount from lab.gap_orders order by order_id, product")
    assert [(item["order_id"], item["client"], item["ordered_on"], item["product"], item["amount"]) for item in made] == sorted(ORDERS, key=lambda item: (item[0], item[3]))
    assert pgh.fetch(pg, "select count(*) as n from lab.gap_search")[0]["n"] == 9, "one search form for each piece"
    index = pgh.fetch(pg, "select indexdef from pg_indexes where schemaname = 'lab' and indexname = 'lab_gap_search_fts_idx'")
    assert len(index) == 1 and "gin" in index[0]["indexdef"].lower()
    pg.exec_driver_sql("delete from lab.pieces where point_id = 'p1'")
    assert pgh.fetch(pg, "select count(*) as n from lab.gap_search")[0]["n"] == 8, "on delete cascade: a piece takes its search form with it"
    assert pgh.fetch(pg, "select count(*) as n from information_schema.tables where table_schema = 'lab' and left(table_name, 4) = 'gap_'")[0]["n"] == 2


@needs_postgres
def test_gap_1_the_pairs_the_confidence_and_the_lift_are_what_python_counts_from_the_same_orders(pg):
    baskets = defaultdict(set)
    for order_id, _, _, product, _ in ORDERS:
        baskets[order_id].add(product)
    total = len(baskets)
    singles = Counter(product for basket in baskets.values() for product in basket)
    pairs = Counter(pair for basket in baskets.values() for pair in itertools.combinations(sorted(basket), 2))

    first = run(pg, 1)
    assert sorted((a, b, n) for a, b, n in first) == sorted((a, b, n) for (a, b), n in pairs.items()) and len(first) == 9 and sum(item[2] for item in first) == 19
    assert [item[2] for item in first] == sorted((item[2] for item in first), reverse=True) and set(first[0]) == {"chatbot", "website", 4}, "website and chatbot are bought together most often"

    second = run(pg, 2)
    for a, b, together, a_to_b, b_to_a, lift in second:
        assert together == pairs[(a, b)]
        assert a_to_b == round(Decimal(together) / singles[a], 3) and b_to_a == round(Decimal(together) / singles[b], 3)
        assert lift == round(Decimal(together) * total / (singles[a] * singles[b]), 3)
    assert [item[5] for item in second] == sorted((item[5] for item in second), reverse=True)
    assert (second[0][0], second[0][1], second[0][5]) == ("email_agent", "whatsapp", Decimal("1.500")), "the highest lift is not the most frequent pair"
    assert second[1][:2] == ("chatbot", "website") and second[1][5] == Decimal("1.371")

    also = run(pg, 3)
    assert also == [("chatbot", 4, Decimal("0.800")), ("whatsapp", 2, Decimal("0.400")), ("care_plan", 1, Decimal("0.200"))], "of the 5 website orders: 4 also hold the chatbot"

    assert run(pg, 4) == [("client_d",)], "client_d has a website and never bought the chatbot"
    never = {client for _, client, _, product, _ in ORDERS if product == "website"} - {client for _, client, _, product, _ in ORDERS if product == "chatbot"}
    assert never == {"client_d"}


@needs_postgres
def test_gap_1_on_the_real_log_each_filing_counts_once_for_each_answer(pg):
    from sqlalchemy import text

    def cite(*docs):
        import json

        return json.dumps([{"doc": doc, "page": page} for page, doc in enumerate(docs, start=1)])

    answers = [
        cite("3M_2018_10K", "3M_2019_10K"),
        cite("3M_2018_10K", "3M_2019_10K", "Apple_2020_10K"),
        cite("Apple_2020_10K"),
        cite("3M_2018_10K", "3M_2018_10K", "Apple_2020_10K"),  # the same filing twice: it counts once
        "[]",
    ]
    for citations in answers:
        pg.execute(text("insert into requests (role, mode, found, citations) values ('guest', 'plain', true, cast(:citations as jsonb))"), {"citations": citations})
    pg.exec_driver_sql("insert into requests (role, mode, found, citations) values ('guest', 'plain', false, '{}'::jsonb)")  # a citations value that is not a list
    assert run(pg, 5) == [("3M_2018_10K", "3M_2019_10K", 2), ("3M_2018_10K", "Apple_2020_10K", 2), ("3M_2019_10K", "Apple_2020_10K", 1)]


@needs_postgres
def test_gap_2_the_growth_is_right_and_the_empty_month_is_the_trap(pg):
    revenue = defaultdict(Decimal)
    orders = defaultdict(set)
    for order_id, _, ordered_on, _, amount in ORDERS:
        revenue[ordered_on.replace(day=1)] += amount
        orders[ordered_on.replace(day=1)].add(order_id)
    months = sorted(revenue)
    assert months == [date(2026, 1, 1), date(2026, 2, 1), date(2026, 4, 1), date(2026, 5, 1)], "March has no order"

    assert run(pg, 6) == [(month, revenue[month], len(orders[month])) for month in months]

    trap = run(pg, 7)
    expected = []
    for index, month in enumerate(months):
        before = revenue[months[index - 1]] if index else None
        expected.append((month, revenue[month], before, round((revenue[month] - before) / before, 3) if before else None))
    assert trap == expected
    assert trap[2] == (date(2026, 4, 1), Decimal("3850.00"), Decimal("4300.00"), Decimal("-0.105")), "April was compared with February: the month before April is March"

    filled = run(pg, 8)
    assert [item[0] for item in filled] == [date(2026, month, 1) for month in range(1, 6)], "every month is there now"
    assert [item[1] for item in filled] == [Decimal("4950.00"), Decimal("4300.00"), Decimal("0"), Decimal("3850.00"), Decimal("4550.00")]
    assert [item[3] for item in filled] == [None, Decimal("-0.131"), Decimal("-1.000"), None, Decimal("0.182")], "March is down by the whole revenue, April has nothing to be compared with"
    assert [item[4] for item in filled] == [Decimal("4950.00"), Decimal("9250.00"), Decimal("9250.00"), Decimal("13100.00"), Decimal("17650.00")], "the running total"


@needs_postgres
def test_gap_2_each_service_is_compared_with_its_own_month_before(pg):
    by_product = defaultdict(lambda: defaultdict(Decimal))
    for _, _, ordered_on, product, amount in ORDERS:
        by_product[product][ordered_on.month] += amount
    result = run(pg, 9)
    assert [item[0] for item in result] == ["care_plan", "chatbot", "email_agent", "website", "whatsapp"] and {item[1] for item in result} == {date(2026, 5, 1)}
    for product, month, revenue, before, growth in result:
        assert revenue == by_product[product][5] and before == by_product[product][4], product
        assert growth == (round((revenue - before) / before, 2) if before else None), product
    assert {item[0]: item[4] for item in result} == {"care_plan": Decimal("0.00"), "chatbot": Decimal("1.00"), "email_agent": Decimal("1.00"), "website": Decimal("0.00"), "whatsapp": Decimal("-0.50")}


@needs_postgres
def test_gap_3_the_title_is_part_of_the_search_form_and_the_weights_decide_the_order(pg):
    assert run(pg, 10) == [("'10k':3A '2020':2A 'appl':1A 'increas':7 'net':5 'sale':6 'servic':4",)]
    assert run(pg, 11) == [(0, 2)], "no piece of Apple says Apple in its text, and the two pieces of the Apple filing are found through the title"

    notes = run(pg, 12)
    assert [item[0] for item in notes] == [1, 2] and notes[0][2] > notes[1][2], "with the usual weights the note that has the words in its title comes first"
    assert notes[1][3] > notes[0][3], "with flat weights the note that says them more often wins: the weights made the difference"

    best = run(pg, 13)
    assert {(doc, page) for doc, page, _ in best} == {("Apple_2020_10K", 22), ("Apple_2020_10K", 23)}
    assert [item[2] for item in best] == sorted((item[2] for item in best), reverse=True) and all(item[2] > 0 for item in best)

    plan = "\n".join(item[0] for item in run(pg, 14))
    assert "gap_search" in plan and "Aggregate" in plan


@needs_postgres
def test_the_exercises_change_nothing(pg):
    before = pgh.fetch(pg, "select (select count(*) from lab.gap_orders) as orders, (select count(*) from lab.gap_search) as searches, (select count(*) from lab.pieces) as pieces")
    for number in range(1, 15):
        run(pg, number)
    assert pgh.fetch(pg, "select (select count(*) from lab.gap_orders) as orders, (select count(*) from lab.gap_search) as searches, (select count(*) from lab.pieces) as pieces") == before
