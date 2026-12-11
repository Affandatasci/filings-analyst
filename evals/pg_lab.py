"""Turn 3: the pgvector lab. Eight ways to search the same pieces, measured on the same questions. It costs 0 Claude cents.

    python -m evals.pg_lab                what it would do (nothing is changed)
    python -m evals.pg_lab --run          build and drop indexes on the table filing_chunks and measure all eight (needs a login that may write)
    options: --queries 100  --k 5  --seed 7  --no-qdrant  --keep none|hnsw|ivfflat  --collection NAME

The eight options: pgvector with no index (exact, the yardstick), HNSW with ef_search 10, 40 and 200, IVFFlat with probes 1, 3 and all lists,
and Qdrant (what the app uses now). The questions are stored pieces: the vector of a random piece is the question, that piece is left out of
the answer, and an option is scored by how many of the exact best k it also finds. So no model is loaded and nothing goes to Claude, Groq or Gemini.
Qdrant is only read. The times include your network to Qdrant and to Supabase, so compare them with care. The lab drops both indexes first and
leaves the table without an index at the end (so the app search stays exact) unless you ask for --keep.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from db import engine as dbengine  # noqa: E402
from db import pgvector  # noqa: E402

PICK_SQL = "select point_id, cast(embedding as text) from filing_chunks order by md5(point_id || :seed) limit :n"
NEAREST_SQL = "select point_id from filing_chunks order by embedding <=> cast(:q as vector) limit :k"
EXPLAIN_NEAREST_SQL = "explain (format json) select point_id from filing_chunks order by embedding <=> cast(:q as vector) limit :k"
SETTING_SQL = "select set_config(:name, :value, false)"
SIZE_SQL = "select pg_relation_size(cast(:name as regclass))"
RESET_SQL = "reset all"


@dataclass(frozen=True)
class Option:
    key: str
    label: str
    kind: str  # exact, hnsw, ivfflat or qdrant
    setting: object  # ef_search or probes; None means no setting (exact, Qdrant) or all the lists (IVFFlat)


OPTIONS = (
    Option("exact", "pgvector, no index (exact)", "exact", None),
    Option("hnsw_10", "pgvector HNSW, ef_search 10", "hnsw", 10),
    Option("hnsw_40", "pgvector HNSW, ef_search 40 (the default)", "hnsw", 40),
    Option("hnsw_200", "pgvector HNSW, ef_search 200", "hnsw", 200),
    Option("ivfflat_1", "pgvector IVFFlat, probes 1 (the default)", "ivfflat", 1),
    Option("ivfflat_3", "pgvector IVFFlat, probes 3", "ivfflat", 3),
    Option("ivfflat_all", "pgvector IVFFlat, every list searched", "ivfflat", None),
    Option("qdrant", "Qdrant (what the app uses now)", "qdrant", None),
)


def nearest_rank(values, share):
    """The value that a share (0.5, 0.95) of the values do not beat, by nearest rank, like the dashboard. 0.0 when there is nothing."""
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)) - 1, 0)] if ordered else 0.0


def overlap(found, truth):
    """How many of the true best pieces were found."""
    return len(set(found) & set(truth))


class PgBackend:
    """pgvector on the table filing_chunks. It owns the two indexes while the lab runs."""

    def __init__(self, connection):
        from sqlalchemy import text

        self.connection = connection
        self.vectors = {}
        self.current = None  # which index exists now: None, hnsw or ivfflat
        self.info = {}
        self.lists = 1
        self.count = int(connection.execute(text(pgvector.COUNT_SQL)).scalar())
        connection.rollback()

    def start(self):
        self._drop_all()
        self.current = None

    def pick(self, number, seed):
        """The ids of the questions: random stored pieces, the same ones for the same seed."""
        from sqlalchemy import text

        records = self.connection.execute(text(PICK_SQL), {"seed": str(seed), "n": int(number)}).all()
        self.connection.rollback()
        self.vectors = {point_id: vector for point_id, vector in records}
        return list(self.vectors)

    def _drop_all(self):
        self.connection.exec_driver_sql(pgvector.DROP_HNSW_SQL)
        self.connection.exec_driver_sql(pgvector.DROP_IVFFLAT_SQL)
        self.connection.commit()

    def _build(self, create_sql, index_name):
        from sqlalchemy import text

        started = time.perf_counter()
        self.connection.exec_driver_sql(create_sql)
        self.connection.exec_driver_sql(pgvector.ANALYZE_SQL)
        self.connection.commit()
        size = self.connection.execute(text(SIZE_SQL), {"name": index_name}).scalar()
        self.connection.rollback()
        return {"build_seconds": round(time.perf_counter() - started, 1), "index_mb": round(int(size) / 1e6, 1)}

    def _set(self, name, value):
        from sqlalchemy import text

        self.connection.execute(text(SETTING_SQL), {"name": name, "value": str(value)})
        self.connection.commit()

    def prepare(self, option):
        wanted = None if option.kind == "exact" else option.kind
        if wanted != self.current:
            self._drop_all()
            self.info = {}
            if wanted == "hnsw":
                self.info = self._build(pgvector.HNSW_SQL, pgvector.HNSW_INDEX)
            elif wanted == "ivfflat":
                self.lists = pgvector.lists_for(self.count)
                self.info = self._build(pgvector.ivfflat_sql(self.lists), pgvector.IVFFLAT_INDEX)
            self.current = wanted
        if option.kind == "hnsw":
            self._set("hnsw.ef_search", option.setting)
        elif option.kind == "ivfflat":
            self._set("ivfflat.probes", option.setting or self.lists)
        # on a table this small the planner may prefer a plain scan; for the index options we want to measure the index
        self._set("enable_seqscan", "off" if option.kind in ("hnsw", "ivfflat") else "on")
        return self.info

    def search(self, option, query_id, k):
        from sqlalchemy import text

        records = self.connection.execute(text(NEAREST_SQL), {"q": self.vectors[query_id], "k": int(k) + 1}).all()
        self.connection.rollback()
        return [point_id for (point_id,) in records if point_id != query_id][: int(k)]

    def index_used(self, option, query_id):
        """True when the plan names the index of this option, False when it does not, None for the options that have no index."""
        from sqlalchemy import text

        if option.kind not in ("hnsw", "ivfflat"):
            return None
        plan = self.connection.execute(text(EXPLAIN_NEAREST_SQL), {"q": self.vectors[query_id], "k": 6}).scalar()
        self.connection.rollback()
        return (pgvector.HNSW_INDEX if option.kind == "hnsw" else pgvector.IVFFLAT_INDEX) in json.dumps(plan)

    def finish(self, keep="none"):
        """Back to the normal settings, and no index (or the one asked for)."""
        self.connection.rollback()
        self.connection.exec_driver_sql(RESET_SQL)
        self._drop_all()
        if keep == "hnsw":
            self.connection.exec_driver_sql(pgvector.HNSW_SQL)
        elif keep == "ivfflat":
            self.connection.exec_driver_sql(pgvector.ivfflat_sql(self.lists))
        self.connection.exec_driver_sql(pgvector.ANALYZE_SQL)
        self.connection.commit()


class QdrantBackend:
    """Qdrant, only read. The question vectors are the ones the PgBackend picked."""

    def __init__(self, client, collection, pg):
        self.client, self.collection, self.pg = client, collection, pg

    def prepare(self, option):
        return {}

    def search(self, option, query_id, k):
        from retrieval.search import _ask_qdrant

        points = _ask_qdrant(self.client, self.collection, json.loads(self.pg.vectors[query_id]), int(k) + 1, None)
        return [str(point.id) for point in points if str(point.id) != query_id][: int(k)]

    def index_used(self, option, query_id):
        return None


def run_lab(backends, options, query_ids, k=5, clock=time.perf_counter, progress=None):
    """Measure every option on every question. backends maps an option kind to an object with prepare, search and index_used.
    The exact option must come first: it is the yardstick. Returns one dict per option."""
    if not query_ids:
        raise ValueError("there are no questions to ask")
    if not options or options[0].kind != "exact":
        raise ValueError("the exact option must come first: it is the yardstick")
    truth, results = {}, []
    for option in options:
        backend = backends[option.kind]
        info = backend.prepare(option) or {}
        milliseconds, found = [], []
        for query_id in query_ids:
            started = clock()
            ids = backend.search(option, query_id, k)
            milliseconds.append((clock() - started) * 1000.0)
            if option.kind == "exact":
                truth[query_id] = ids
            else:
                found.append(overlap(ids, truth[query_id]))
        exact = option.kind == "exact"
        results.append({
            "key": option.key, "label": option.label, "kind": option.kind, "setting": option.setting,
            "found_average": float(k) if exact else round(sum(found) / len(found), 2),
            "found_worst": k if exact else min(found),
            "p50_ms": round(nearest_rank(milliseconds, 0.5), 1),
            "p95_ms": round(nearest_rank(milliseconds, 0.95), 1),
            "index_used": backend.index_used(option, query_ids[0]),
            "build_seconds": info.get("build_seconds"),
            "index_mb": info.get("index_mb"),
        })
        if progress:
            progress(results[-1])
    return results


def _cell(value):
    return "-" if value is None else ("yes" if value is True else "NO" if value is False else str(value))


def format_report(results, k, questions, pieces):
    head = ["#", "option", "found of " + str(k), "worst", "p50 ms", "p95 ms", "index used", "build s", "index MB"]
    table = [head]
    for number, item in enumerate(results, 1):
        found = (str(item["found_average"]) + " (yardstick)") if item["kind"] == "exact" else str(item["found_average"])
        table.append([str(number), item["label"], found, str(item["found_worst"]), str(item["p50_ms"]), str(item["p95_ms"]),
                      _cell(item["index_used"]), _cell(item["build_seconds"]), _cell(item["index_mb"])])
    widths = [max(len(line[column]) for line in table) for column in range(len(head))]
    lines = ["Each option answered " + str(questions) + " questions over " + str(pieces) + " pieces. 'found' is the average number of the exact best "
             + str(k) + " that the option also returned; 'worst' is its worst question."]
    for line in table:
        lines.append("  ".join(cell.ljust(widths[column]) for column, cell in enumerate(line)).rstrip())
    return "\n".join(lines)


def save_results(results, settings, folder=None):
    folder = Path(folder) if folder else config.RESULTS_DIR / "pg_lab"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ("pg_lab_" + datetime.now(timezone.utc).isoformat(timespec="seconds")[:19].replace("-", "").replace(":", "").replace("T", "_") + ".json")
    target.write_text(json.dumps({"settings": settings, "results": results}, indent=2), encoding="utf-8")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evals.pg_lab", description="Measure eight ways to search the same pieces.")
    parser.add_argument("--run", action="store_true", help="really run (build and drop indexes on filing_chunks)")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-qdrant", action="store_true", help="measure only the seven pgvector options")
    parser.add_argument("--keep", choices=("none", "hnsw", "ivfflat"), default="none", help="the index to leave on the table at the end")
    parser.add_argument("--collection", default=None, help="the Qdrant collection (default: config.COLLECTION)")
    args = parser.parse_args(argv)

    print("COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents")
    if not dbengine.database_url():
        print("DATABASE_URL is not set. Put the whole Supabase connection text in .env as DATABASE_URL=...")
        return 2
    try:
        with dbengine.get_engine(read_only=not args.run).connect() as connection:
            found = pgvector.status(connection)
            connection.rollback()
            if not found["installed"] or not found["table"] or not found["pieces"]:
                print("The table filing_chunks is not ready. Run  python -m db.pgvector status  and then  python -m db.pgvector copy --yes")
                return 2
            minimum = max(args.queries * 2, 200)
            if found["pieces"] < minimum:
                print("Only " + str(found["pieces"]) + " pieces are in the table, too few for a fair test with " + str(args.queries)
                      + " questions (at least " + str(minimum) + "). Copy the whole collection first.")
                return 2
            options = [option for option in OPTIONS if not (args.no_qdrant and option.kind == "qdrant")]
            print("The table filing_chunks holds " + str(found["pieces"]) + " pieces. The options:")
            for number, option in enumerate(options, 1):
                print("  " + str(number) + "  " + option.label)
            if not args.run:
                print("\nDry run: nothing was changed. --run drops both indexes, builds one HNSW and one IVFFlat index in turn, asks "
                      + str(args.queries) + " questions of each option and writes the result to results\\pg_lab. It takes a few minutes.")
                return 0
            return _run(args, connection, options)
    except Exception as err:  # noqa: BLE001
        print("The database call failed: " + dbengine.describe_error(err))
        return 2


def _run(args, connection, options):
    pg = PgBackend(connection)
    backends = {"exact": pg, "hnsw": pg, "ivfflat": pg}
    if any(option.kind == "qdrant" for option in options):
        from retrieval.search import get_client

        backends["qdrant"] = QdrantBackend(get_client(), args.collection or config.COLLECTION, pg)
    try:
        pg.start()
        query_ids = pg.pick(args.queries, args.seed)
        results = run_lab(backends, options, query_ids, k=args.k,
                          progress=lambda item: print("  done: " + item["label"] + ", found " + str(item["found_average"]) + " of " + str(args.k)))
    finally:
        pg.finish(args.keep)
    print()
    print(format_report(results, args.k, len(query_ids), pg.count))
    settings = {"queries": len(query_ids), "k": args.k, "seed": args.seed, "pieces": pg.count, "lists": pg.lists, "kept_index": args.keep}
    print("\nSaved: " + str(save_results(results, settings)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
