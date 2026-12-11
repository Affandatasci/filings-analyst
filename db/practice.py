"""Turn 3: your old SQL practice, run on the real request log.

    python -m db.practice --list             the 16 queries and what each one teaches
    python -m db.practice                    run all 16, print the first records of each, save each result as a file in results\\sql_practice
    python -m db.practice p08_running_total  run only the named ones

The queries are in db\\practice.sql. They read the tables requests (the log of the app). Only counts, sums and averages come out: no question
and no answer text. The files in results\\sql_practice are the saved proof that the 24-query practice of the old data_analyst_sql.sql works
on real data (the old file had 10 made-up sales records and no saved results).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db import engine as dbengine  # noqa: E402

PRACTICE = Path(__file__).resolve().parent / "practice.sql"
HEADER = re.compile(r"^-- query: ([a-z0-9_]+) \| ([^|]+) \| (.+)$")
SHOW = 6


def read_queries(path=None):
    """[(name, title, lesson, sql)] in file order. A query starts at its header line and ends at the next header or the end."""
    found, current = [], None
    for line in (path or PRACTICE).read_text(encoding="utf-8").splitlines():
        match = HEADER.match(line)
        if match:
            current = [match.group(1), match.group(2).strip(), match.group(3).strip(), []]
            found.append(current)
        elif current is not None:
            current[3].append(line)
    queries = []
    for name, title, lesson, lines in found:
        body = "\n".join(lines).strip().rstrip(";").strip()
        if not body:
            raise ValueError("the query " + name + " has no SQL")
        queries.append((name, title, lesson, body))
    return queries


def run_query(connection, sql):
    """(the column names, the records) of one query. The SQL is a fixed text from practice.sql."""
    result = connection.exec_driver_sql(sql)
    return list(result.keys()), [tuple(record) for record in result.fetchall()]


def save_csv(folder, name, columns, records):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (name + ".csv")
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(records)
    return target


def show(columns, records, limit=SHOW):
    cells = [[str(value) for value in record] for record in records[:limit]]
    widths = [max([len(str(column))] + [len(item[number]) for item in cells]) for number, column in enumerate(columns)]
    print("  " + " | ".join(str(column).ljust(widths[number]) for number, column in enumerate(columns)))
    for item in cells:
        print("  " + " | ".join(value.ljust(widths[number]) for number, value in enumerate(item)))
    if len(records) > limit:
        print("  ... and " + str(len(records) - limit) + " more (all of them are in the saved file)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m db.practice", description="Run the old SQL practice on the request log.")
    parser.add_argument("names", nargs="*", help="query names (default: all)")
    parser.add_argument("--list", action="store_true", help="only list the queries")
    parser.add_argument("--no-save", action="store_true", help="do not write the files")
    args = parser.parse_args(argv)

    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents")
    queries = read_queries()
    if args.list:
        for name, title, lesson, _ in queries:
            print(name.ljust(28) + title + ": " + lesson)
        return 0
    wanted = [query for query in queries if not args.names or query[0] in args.names]
    unknown = [name for name in args.names if name not in [query[0] for query in queries]]
    if unknown:
        print("No query with the name: " + ", ".join(unknown) + ". Try  python -m db.practice --list")
        return 2
    if not dbengine.database_url():
        print("DATABASE_URL is not set. Put the whole Supabase connection text in .env as DATABASE_URL=...")
        return 2
    folder = config.RESULTS_DIR / "sql_practice"
    failed = 0
    try:
        with dbengine.get_engine().connect() as connection:  # read-only transactions
            for name, title, lesson, sql in wanted:
                print("\n" + name + "  " + title + ": " + lesson)
                try:
                    columns, records = run_query(connection, sql)
                except Exception as err:  # noqa: BLE001
                    connection.rollback()
                    failed += 1
                    print("  FAILED: " + dbengine.describe_error(err))
                    continue
                show(columns, records)
                if not args.no_save:
                    save_csv(folder, name, columns, records)
    except Exception as err:  # noqa: BLE001
        print("The database call failed: " + dbengine.describe_error(err))
        return 2
    print("\n" + str(len(wanted) - failed) + " of " + str(len(wanted)) + " queries ran." + ("" if args.no_save else " The results are in " + str(folder) + "."))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
