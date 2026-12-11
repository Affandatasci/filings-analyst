"""Turn 2: the chart data of the dashboard (monitor\\charts.py). Plain arithmetic, no network, no key, no Streamlit.

    python -m pytest -q tests\\test_charts.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monitor import charts, metrics  # noqa: E402


def rec(when, mode="plain", cents=1.0, seconds=2.0, blocked="", no_citation=False, thumb=None, source="app"):
    return {"created_at": when, "source": source, "mode": mode, "cost_cents": cents, "seconds": seconds, "blocked": blocked, "no_citation": no_citation, "thumb": thumb}


def test_cost_per_task_is_by_day_and_mode_and_leaves_out_blocked_and_other_sources():
    records = [
        rec("2026-11-02T10:00:00+00:00", cents=1.0), rec("2026-11-02T11:00:00+00:00", cents=2.0), rec("2026-11-02T12:00:00+00:00", mode="agent", cents=4.0),
        rec("2026-11-02T13:00:00+00:00", cents=50.0, blocked="advice"), rec("2026-11-02T14:00:00+00:00", cents=60.0, source="eval"), rec("2026-11-03T10:00:00Z", cents=0.5),
    ]
    assert charts.cost_per_task(records) == [
        {"day": "2026-11-02", "mode": "agent", "answers": 1, "avg_cents": 4.0, "total_cents": 4.0},
        {"day": "2026-11-02", "mode": "plain", "answers": 2, "avg_cents": 1.5, "total_cents": 3.0},
        {"day": "2026-11-03", "mode": "plain", "answers": 1, "avg_cents": 0.5, "total_cents": 0.5},
    ]
    assert charts.cost_per_task([]) == [] and charts.p95_by_day([]) == [] and charts.weekly_drift([]) == []


def test_a_request_late_on_a_sunday_in_another_time_zone_counts_on_the_utc_day():
    moved = rec("2026-11-09T03:00:00+05:00")  # 22:00 UTC on Sunday the 8th
    assert charts.cost_per_task([moved])[0]["day"] == "2026-11-08" and charts.weekly_drift([moved])[0]["week"] == "2026-11-02"
    assert charts.weekly_drift([rec("2026-11-09T00:00:00+00:00")])[0]["week"] == "2026-11-09"


def test_the_slowest_one_in_20_is_the_same_rule_as_the_tile_on_the_dashboard():
    times = [float(number) for number in (5, 1, 9, 3, 7, 2, 8, 4, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)]
    records = [rec("2026-11-02T10:00:00+00:00", seconds=seconds) for seconds in times]
    assert charts.p95_by_day(records) == [{"day": "2026-11-02", "mode": "plain", "answers": 20, "p95_seconds": metrics.slowest_one_in_20(times)}]
    assert metrics.slowest_one_in_20(times) == 19.0


def test_rounding_is_half_up_like_postgres_and_not_to_the_even_number():
    assert charts.per_100(1, 16) == 6.3 and charts.per_100(1, 8) == 12.5 and charts.per_100(0, 5) == 0.0 and charts.per_100(1, 0) is None
    assert charts.average([0.25, 0.26], 1) == 0.3 and charts.average([], 2) is None and charts.average([None, 1], 1) == 0.5
    assert charts.change(0.15432, 0.1) == 0.05432 and charts.change(None, 1) is None and charts.change(1, None) is None


def test_weekly_drift_has_one_entry_per_week_with_the_change_against_the_week_before():
    records = [
        rec("2026-11-02T10:00:00+00:00", cents=1.0, seconds=2.0), rec("2026-11-03T10:00:00+00:00", cents=2.0, seconds=4.0, no_citation=True, thumb=-1),
        rec("2026-11-04T10:00:00+00:00", cents=1.0, seconds=3.0, thumb=1), rec("2026-11-05T10:00:00+00:00", cents=1.0, seconds=1.0),
        rec("2026-11-17T10:00:00+00:00", cents=3.0, seconds=8.0, no_citation=True), rec("2026-11-18T10:00:00+00:00", cents=3.0, seconds=6.0),
        rec("2026-11-18T11:00:00+00:00", cents=9.0, seconds=60.0, blocked="advice"),
    ]
    first, second = charts.weekly_drift(records)
    assert first == {"week": "2026-11-02", "answers": 4, "no_citation_per_100": 25.0, "thumbs_down_per_100": 50.0, "avg_cents": 1.25, "p95_seconds": 4.0,
                     "no_citation_change": None, "p95_change": None, "avg_cents_change": None}
    assert second == {"week": "2026-11-16", "answers": 2, "no_citation_per_100": 50.0, "thumbs_down_per_100": None, "avg_cents": 3.0, "p95_seconds": 8.0,
                      "no_citation_change": 25.0, "p95_change": 4.0, "avg_cents_change": 1.75}, "the week with no traffic in between is skipped, and the blocked request is left out"


def test_the_wide_shape_is_what_the_streamlit_charts_take():
    long = [{"day": "2026-11-03", "mode": "plain", "v": 2.0}, {"day": "2026-11-02", "mode": "agent", "v": 4.0}, {"day": "2026-11-02", "mode": "plain", "v": 1.0}]
    assert charts.wide(long, "day", "mode", "v") == {"day": ["2026-11-02", "2026-11-03"], "agent": [4.0, None], "plain": [1.0, 2.0]}
    assert charts.wide([], "day", "mode", "v") == {"day": []}
