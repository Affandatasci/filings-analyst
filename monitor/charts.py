"""Turn 2: chart data for the dashboard, made from request records. Free: no Claude call, no Streamlit, no pandas.

It only reads the dicts that monitor.store gives back, so it works for Supabase and for the local files alike.
db\\schema.sql (v_cost_per_task, v_latency_p95, v_weekly_drift) does the same sums inside Postgres, and both places follow the same rules:
  - only answered requests of the public app (nothing blocked, source app)
  - a day starts at midnight UTC and a week starts on Monday
  - the slowest 1 in 20 is the 95th place of the sorted times (metrics.slowest_one_in_20, percentile_disc in SQL)
  - an average is rounded half up, as Postgres does
tests\\test_charts.py checks these numbers against the plain arithmetic, and tests\\test_db_views.py against a real Postgres.
"""
from collections import defaultdict
from datetime import timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal

from monitor import metrics


def answered(records):
    return [item for item in records if not item.get("blocked") and (item.get("source") or "app") == "app"]


def _day(item):
    return metrics.when(item).astimezone(timezone.utc).date()


def _number(value):
    return Decimal(str(value if value is not None else 0))


def _round(value, places):
    return float(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def per_100(part, whole):
    """part out of whole as a number out of 100 with one decimal, rounded half up. None when there is no whole."""
    return _round(Decimal(100 * part) / Decimal(whole), 1) if whole else None


def average(values, places):
    """The average of numbers rounded half up to places decimals. None for an empty list."""
    numbers = [_number(value) for value in values]
    return _round(sum(numbers) / len(numbers), places) if numbers else None


def change(now, before):
    """now minus before without float noise, or None when either is missing."""
    return None if now is None or before is None else float(_number(now) - _number(before))


def cost_per_task(records):
    """One entry per UTC day and mode: answers, average cents and total cents of an answered question. Oldest first."""
    groups = defaultdict(list)
    for item in answered(records):
        groups[(_day(item).isoformat(), item.get("mode") or "plain")].append(item)
    found = []
    for (day, mode), items in sorted(groups.items()):
        cents = [item.get("cost_cents") for item in items]
        found.append({"day": day, "mode": mode, "answers": len(items), "avg_cents": average(cents, 5),
                      "total_cents": _round(sum(_number(value) for value in cents), 4)})
    return found


def p95_by_day(records):
    """One entry per UTC day and mode: answers and the slowest 1 in 20 in seconds. Oldest first."""
    groups = defaultdict(list)
    for item in answered(records):
        groups[(_day(item).isoformat(), item.get("mode") or "plain")].append(float(item.get("seconds") or 0.0))
    return [{"day": day, "mode": mode, "answers": len(times), "p95_seconds": metrics.slowest_one_in_20(times)}
            for (day, mode), times in sorted(groups.items())]


def weekly_drift(records):
    """One entry per UTC week (it starts on Monday) that had answers, oldest first, with the change against the previous week in the list."""
    groups = defaultdict(list)
    for item in answered(records):
        day = _day(item)
        groups[(day - timedelta(days=day.weekday())).isoformat()].append(item)
    weeks, previous = [], None
    for week, items in sorted(groups.items()):
        rated = [item for item in items if item.get("thumb") in (1, -1)]
        entry = {
            "week": week,
            "answers": len(items),
            "no_citation_per_100": per_100(sum(bool(item.get("no_citation")) for item in items), len(items)),
            "thumbs_down_per_100": per_100(sum(item.get("thumb") == -1 for item in rated), len(rated)),
            "avg_cents": average([item.get("cost_cents") for item in items], 5),
            "p95_seconds": metrics.slowest_one_in_20([float(item.get("seconds") or 0.0) for item in items]),
        }
        before = previous or {}
        entry["no_citation_change"] = change(entry["no_citation_per_100"], before.get("no_citation_per_100"))
        entry["p95_change"] = change(entry["p95_seconds"], before.get("p95_seconds"))
        entry["avg_cents_change"] = change(entry["avg_cents"], before.get("avg_cents"))
        weeks.append(entry)
        previous = entry
    return weeks


def wide(records, index, column, value):
    """Long records as the shape that st.bar_chart and st.line_chart like: {"day": [...], "plain": [...], "agent": [...]}.
    A point that has no number stays None."""
    points = sorted({item[index] for item in records})
    table = {index: points}
    for name in sorted({item[column] for item in records}):
        lookup = {item[index]: item[value] for item in records if item[column] == name}
        table[name] = [lookup.get(point) for point in points]
    return table
