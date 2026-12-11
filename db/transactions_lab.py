"""Turn 12: transactions and locks, step by step, with two connections to the same database and three small tables of your own in the schema lab.

    python -m db.transactions_lab            run the eight steps on DATABASE_URL (the login must be allowed to write; it writes only into the schema lab)
    python -m db.transactions_lab --clean    drop the three tables of this lab (lab.tx_accounts, lab.tx_jobs and lab.tx_duty)

It costs nothing, loads no model and never touches requests, eval_runs or filing_chunks. It needs about ten seconds on a local Postgres, more on a hosted one.
Every statement is a fixed text. The only part that is ever put into a text is the schema name, and that goes through psycopg2.sql.Identifier (db\\psycopg2_lab.py).

What each step shows, in the order it runs:
  1. All or nothing: money leaves one account, the second step fails, and rollback gives it back. The total never changes.
  2. Two isolation levels: another connection commits a change while this one is reading. READ COMMITTED sees it at once, REPEATABLE READ keeps its snapshot.
  3. The lost update: two connections read the same balance, both add 100, and one of the two additions is lost.
  4. The fix: SELECT ... FOR UPDATE makes the second connection wait for the first, and then it reads the new balance.
  5. NOWAIT and SKIP LOCKED: refuse to wait, or take only the records nobody else holds (how two workers share one queue).
  6. A deadlock: two connections lock the same two accounts in opposite order. Postgres stops one of them. The cure is one order for everybody.
  7. Write skew: two connections each check a rule and then change a different record, and together they break the rule. SERIALIZABLE stops one and the program tries again.
  8. Guards: an advisory lock (a lock on a number of your own), a lock timeout and a statement timeout, so nothing waits for ever.
Locks wait for the end of a transaction, so a transaction that stays open (a forgotten commit) is the usual cause of a database that seems frozen.
On a pooler in transaction mode (Supabase port 6543) keep every lock inside one transaction, as this lab does.
"""
import argparse
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import engine as dbengine  # noqa: E402
from db import psycopg2_lab  # noqa: E402
from db.psycopg2_lab import check_schema, fill  # noqa: E402

SCHEMA = "lab"
FLAGS = "COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents"
TABLES = ("tx_accounts", "tx_jobs", "tx_duty")
WAIT_SECONDS = 20  # a step that is not finished after this long is a bug in the lab, and says so
ADVISORY_KEY = 424242

CREATE_SCHEMA = "create schema if not exists {schema}"
DROP_TABLE = "drop table if exists {schema}.{name}"
CREATE_ACCOUNTS = "create table {schema}.tx_accounts (id integer primary key, owner text not null, cents bigint not null check (cents >= 0))"
CREATE_JOBS = "create table {schema}.tx_jobs (id integer primary key, name text not null, taken_by text)"
CREATE_DUTY = "create table {schema}.tx_duty (owner text primary key, on_duty boolean not null)"
SEED_ACCOUNTS = "insert into {schema}.tx_accounts (id, owner, cents) values (1, 'ana', 10000), (2, 'ben', 5000)"
SEED_JOBS = "insert into {schema}.tx_jobs (id, name) select g, 'job ' || g::text from generate_series(1, 4) as g"
SEED_DUTY = "insert into {schema}.tx_duty (owner, on_duty) values ('ana', true), ('ben', true)"
READ_BALANCE = "select cents from {schema}.tx_accounts where owner = %s"
READ_BALANCE_LOCKED = "select cents from {schema}.tx_accounts where owner = %s for update"
READ_BALANCE_NOWAIT = "select cents from {schema}.tx_accounts where owner = %s for update nowait"
TOTAL = "select sum(cents) from {schema}.tx_accounts"
MOVE_OUT = "update {schema}.tx_accounts set cents = cents - %s where owner = %s"
MOVE_IN = "update {schema}.tx_accounts set cents = cents + %s where owner = %s"
SET_BALANCE = "update {schema}.tx_accounts set cents = %s where owner = %s"
TOUCH_ID = "update {schema}.tx_accounts set cents = cents where id = %s"
CLAIM_JOBS = "select id from {schema}.tx_jobs where taken_by is null order by id limit 2 for update skip locked"
TAKE_JOB = "update {schema}.tx_jobs set taken_by = %s where id = %s"
COUNT_FREE_JOBS = "select count(*) from {schema}.tx_jobs where taken_by is null"
COUNT_ON_DUTY = "select count(*) from {schema}.tx_duty where on_duty"
GO_OFF_DUTY = "update {schema}.tx_duty set on_duty = false where owner = %s"
ADVISORY = "select pg_try_advisory_xact_lock(%s)"
SET_STATEMENT_TIMEOUT = "set local statement_timeout = '150ms'"
SET_LOCK_TIMEOUT = "set local lock_timeout = '150ms'"
SLEEP = "select pg_sleep(2)"


# ---------- small helpers ----------

@contextmanager
def opened(connect, count=2):
    """`count` new connections that are rolled back and closed at the end, whatever happens."""
    connections = [connect() for _ in range(count)]
    try:
        yield connections
    finally:
        for connection in connections:
            try:
                connection.rollback()
            except Exception:  # noqa: BLE001 - a connection that is already closed cannot be rolled back, and that is fine
                pass
            connection.close()


def one(connection, template, schema, values=()):
    """Run one statement and return its first value, or None when it gives back nothing."""
    cursor = connection.cursor()
    cursor.execute(fill(template, schema), values)
    found = cursor.fetchone() if cursor.description else None
    return found[0] if found else None


def balance(connection, schema, owner):
    return one(connection, READ_BALANCE, schema, (owner,))


def run_statement(connection, template, schema, values=()):
    cursor = connection.cursor()
    cursor.execute(fill(template, schema), values)
    return cursor.rowcount


def reset(connect, schema):
    """Make the three tables again, with their starting records. Every run and several steps start from here."""
    with opened(connect, 1) as (connection,):
        cursor = connection.cursor()
        cursor.execute(fill(CREATE_SCHEMA, schema))
        for name in TABLES:
            cursor.execute(fill(DROP_TABLE, schema, name=name))
        for template in (CREATE_ACCOUNTS, CREATE_JOBS, CREATE_DUTY, SEED_ACCOUNTS, SEED_JOBS, SEED_DUTY):
            cursor.execute(fill(template, schema))
        connection.commit()


def in_thread(function, *args):
    """Start function(*args) in its own thread. The thread keeps its result, or its error, in .outcome."""

    class Worker(threading.Thread):
        outcome = None

        def run(self):
            try:
                self.outcome = function(*args)
            except Exception as err:  # noqa: BLE001 - kept, so the main thread can name it
                self.outcome = err

    worker = Worker(daemon=True)
    worker.start()
    return worker


def finish(worker):
    worker.join(WAIT_SECONDS)
    if worker.is_alive():
        raise RuntimeError("a step of the lab did not finish in " + str(WAIT_SECONDS) + " seconds")
    if isinstance(worker.outcome, Exception):
        raise worker.outcome
    return worker.outcome


def error_name(outcome):
    return type(outcome).__name__ if isinstance(outcome, Exception) else ""


# ---------- the eight steps ----------

def step_1_all_or_nothing(connect, schema, say):
    reset(connect, schema)
    with opened(connect, 1) as (connection,):
        total_before = one(connection, TOTAL, schema)
        run_statement(connection, MOVE_OUT, schema, (2500, "ana"))
        run_statement(connection, MOVE_IN, schema, (2500, "ben"))
        connection.commit()
        kept = (balance(connection, schema, "ana"), balance(connection, schema, "ben"))
        run_statement(connection, MOVE_OUT, schema, (500, "ana"))
        inside = balance(connection, schema, "ana")  # the same transaction sees its own change
        if run_statement(connection, MOVE_IN, schema, (500, "nobody")) != 1:  # no such account: nothing arrived
            connection.rollback()
        after = (balance(connection, schema, "ana"), balance(connection, schema, "ben"))
        total_after = one(connection, TOTAL, schema)
        connection.commit()
    say("1. all or nothing: a transfer of 2,500 was kept (ana " + str(kept[0]) + ", ben " + str(kept[1]) + "). A second transfer took 500 from ana (inside the transaction she had "
        + str(inside) + "), found no account to pay into, and rollback gave it back: ana " + str(after[0]) + ", ben " + str(after[1]) + ". Total " + str(total_before) + " before, " + str(total_after) + " after.")
    return {"kept": kept, "inside": inside, "after": after, "total_before": total_before, "total_after": total_after}


def step_2_isolation_levels(connect, schema, say):
    found = {}
    for level in ("READ COMMITTED", "REPEATABLE READ"):
        reset(connect, schema)
        with opened(connect) as (reader, writer):
            reader.set_session(isolation_level=level)
            first = balance(reader, schema, "ana")
            run_statement(writer, MOVE_IN, schema, (100, "ana"))
            writer.commit()
            second = balance(reader, schema, "ana")  # the same transaction, a later statement
            reader.commit()
            third = balance(reader, schema, "ana")  # a new transaction
        found[level] = (first, second, third)
    say("2. isolation levels: another connection added 100 and committed while this one was reading. READ COMMITTED read " + ", ".join(str(item) for item in found["READ COMMITTED"])
        + " (it sees the new balance at the next statement). REPEATABLE READ read " + ", ".join(str(item) for item in found["REPEATABLE READ"]) + " (the same snapshot until the transaction ends).")
    return found


def step_3_lost_update(connect, schema, say):
    reset(connect, schema)
    with opened(connect) as (first, second):
        seen_first = balance(first, schema, "ana")
        seen_second = balance(second, schema, "ana")  # both read 10000, and both will write what they read plus 100
        run_statement(first, SET_BALANCE, schema, (seen_first + 100, "ana"))
        first.commit()
        run_statement(second, SET_BALANCE, schema, (seen_second + 100, "ana"))
        second.commit()
        final = balance(second, schema, "ana")
        second.commit()
    say("3. lost update: two connections each read " + str(seen_first) + " and each wrote the balance plus 100. The balance is " + str(final) + ", not " + str(seen_first + 200) + ". One addition was lost, and nothing complained.")
    return {"seen": seen_first, "final": final, "lost": seen_first + 200 - final}


def step_4_for_update(connect, schema, say):
    reset(connect, schema)
    with opened(connect) as (first, second):
        seen_first = one(first, READ_BALANCE_LOCKED, schema, ("ana",))  # the record is locked until this transaction ends
        waited = []

        def other():
            started = time.monotonic()
            seen = one(second, READ_BALANCE_LOCKED, schema, ("ana",))  # waits here
            waited.append(time.monotonic() - started)
            run_statement(second, SET_BALANCE, schema, (seen + 100, "ana"))
            second.commit()
            return seen

        worker = in_thread(other)
        time.sleep(0.3)
        run_statement(first, SET_BALANCE, schema, (seen_first + 100, "ana"))
        first.commit()
        seen_second = finish(worker)
        final = balance(first, schema, "ana")
        first.commit()
    say("4. FOR UPDATE: the second connection waited " + format(waited[0], ".1f") + " seconds for the first to commit, then read " + str(seen_second) + " (not " + str(seen_first)
        + ") and added its 100. The balance is " + str(final) + ": both additions are there.")
    return {"seen_first": seen_first, "seen_second": seen_second, "final": final, "waited": waited[0]}


def step_5_nowait_and_skip_locked(connect, schema, say):
    reset(connect, schema)
    with opened(connect) as (first, second):
        one(first, READ_BALANCE_LOCKED, schema, ("ana",))
        refused = ""
        try:
            one(second, READ_BALANCE_NOWAIT, schema, ("ana",))
        except Exception as err:  # noqa: BLE001 - the class name is the lesson
            refused = error_name(err)
            second.rollback()
        first.rollback()
        mine = [item[0] for item in _claim(first, schema)]  # worker one takes the first two jobs and keeps the locks
        theirs = [item[0] for item in _claim(second, schema)]  # worker two skips what is locked and takes the next two
        for worker, jobs, name in ((first, mine, "worker one"), (second, theirs, "worker two")):
            for job in jobs:
                run_statement(worker, TAKE_JOB, schema, (name, job))
            worker.commit()
        left = one(first, COUNT_FREE_JOBS, schema)
        first.commit()
    say("5. NOWAIT and SKIP LOCKED: a second connection that asked for a locked account with NOWAIT was refused at once (" + refused + "). Two workers asked for the next two jobs: worker one got "
        + str(mine) + ", worker two got " + str(theirs) + ". Nobody waited and no job was taken twice. Jobs left: " + str(left) + ".")
    return {"refused": refused, "one": mine, "two": theirs, "left": left}


def _claim(connection, schema):
    cursor = connection.cursor()
    cursor.execute(fill(CLAIM_JOBS, schema))
    return cursor.fetchall()


def _cross(connect, schema, orders):
    """Two threads, each with its own connection: each locks its first account, waits for the other to do the same, then asks for its second account.
    When both start with the same account the second thread cannot even get its first lock until the first is done, so nobody waits for anybody."""
    from psycopg2 import errors

    ready = threading.Barrier(2) if orders[0][0] != orders[1][0] else None

    def work(order):
        connection = connect()
        try:
            run_statement(connection, TOUCH_ID, schema, (order[0],))
            if ready is not None:
                ready.wait(WAIT_SECONDS)
            run_statement(connection, TOUCH_ID, schema, (order[1],))
            connection.commit()
            return "done"
        except errors.DeadlockDetected:
            connection.rollback()
            return "deadlock"
        finally:
            connection.close()

    workers = [in_thread(work, order) for order in orders]
    return [finish(worker) for worker in workers]


def step_6_deadlock(connect, schema, say):
    reset(connect, schema)
    started = time.monotonic()
    crossed = _cross(connect, schema, ((1, 2), (2, 1)))  # opposite order
    seconds = time.monotonic() - started
    reset(connect, schema)
    ordered = _cross(connect, schema, ((1, 2), (1, 2)))  # the same order for both
    say("6. deadlock: ana first and ben second for one connection, ben first and ana second for the other. After about " + format(seconds, ".1f") + " seconds Postgres stopped one of them ("
        + str(crossed.count("deadlock")) + " deadlock, " + str(crossed.count("done")) + " done). With one order for both, the results were " + " and ".join(ordered) + ".")
    return {"crossed": sorted(crossed), "ordered": ordered, "seconds": seconds}


def _go_off_duty(connection, schema, owner, count_first):
    """The rule: at least one person stays on duty. Check the count, then change this person. Returns what was done."""
    seen = count_first if count_first is not None else one(connection, COUNT_ON_DUTY, schema)
    if seen >= 2:
        run_statement(connection, GO_OFF_DUTY, schema, (owner,))
        return "off duty"
    return "stayed on duty"


def step_7_write_skew(connect, schema, say):
    from psycopg2 import errors

    found = {}
    for level in ("REPEATABLE READ", "SERIALIZABLE"):
        reset(connect, schema)
        with opened(connect) as (first, second):
            first.set_session(isolation_level=level)
            second.set_session(isolation_level=level)
            seen_first = one(first, COUNT_ON_DUTY, schema)  # both see two people on duty
            seen_second = one(second, COUNT_ON_DUTY, schema)
            _go_off_duty(first, schema, "ana", seen_first)
            first.commit()
            stopped = False
            tries = 1
            try:
                _go_off_duty(second, schema, "ben", seen_second)
                second.commit()
            except errors.SerializationFailure:
                stopped = True
                second.rollback()
                tries += 1
                _go_off_duty(second, schema, "ben", None)  # the program tries again: now it sees one person on duty
                second.commit()
            left = one(first, COUNT_ON_DUTY, schema)
            first.commit()
        found[level] = {"stopped": stopped, "tries": tries, "on_duty": left}
    plain, strict = found["REPEATABLE READ"], found["SERIALIZABLE"]
    say("7. write skew: both connections saw two people on duty and each sent a different person home. With REPEATABLE READ both went through and " + str(plain["on_duty"])
        + " people are on duty: the rule is broken. With SERIALIZABLE Postgres stopped one (" + ("yes" if strict["stopped"] else "no") + "), the program tried again, saw one person and kept them: "
        + str(strict["on_duty"]) + " on duty after " + str(strict["tries"]) + " tries.")
    return found


def step_8_guards(connect, schema, say):
    from psycopg2 import errors

    reset(connect, schema)
    found = {}
    with opened(connect) as (first, second):
        found["lock_one"] = _advisory(first)
        found["lock_two_while_held"] = _advisory(second)
        first.commit()
        found["lock_two_after_commit"] = _advisory(second)
        second.commit()
        started = time.monotonic()
        cursor = second.cursor()
        cursor.execute(SET_STATEMENT_TIMEOUT)
        try:
            cursor.execute(SLEEP)
            found["statement_timeout"] = ""
        except errors.QueryCanceled as err:
            found["statement_timeout"] = type(err).__name__
            second.rollback()
        found["statement_seconds"] = time.monotonic() - started
        one(first, READ_BALANCE_LOCKED, schema, ("ana",))
        started = time.monotonic()
        cursor = second.cursor()
        cursor.execute(SET_LOCK_TIMEOUT)
        try:
            cursor.execute(fill(READ_BALANCE_LOCKED, schema), ("ana",))
            found["lock_timeout"] = ""
        except errors.LockNotAvailable as err:
            found["lock_timeout"] = type(err).__name__
            second.rollback()
        found["lock_seconds"] = time.monotonic() - started
        first.rollback()
    say("8. guards: an advisory lock on the number " + str(ADVISORY_KEY) + " was taken by the first connection (" + str(found["lock_one"]) + "), refused to the second while it was held (" + str(found["lock_two_while_held"])
        + ") and given after the commit (" + str(found["lock_two_after_commit"]) + "). A query that needed 2 seconds was cut after " + format(found["statement_seconds"], ".1f") + " seconds (" + found["statement_timeout"]
        + "), and a wait for a locked account was cut after " + format(found["lock_seconds"], ".1f") + " seconds (" + found["lock_timeout"] + ").")
    return found


def _advisory(connection):
    cursor = connection.cursor()
    cursor.execute(ADVISORY, (ADVISORY_KEY,))
    return cursor.fetchone()[0]


STEPS = (step_1_all_or_nothing, step_2_isolation_levels, step_3_lost_update, step_4_for_update,
         step_5_nowait_and_skip_locked, step_6_deadlock, step_7_write_skew, step_8_guards)


def run(connect, schema=SCHEMA, say=print):
    """Run the eight steps. connect() must give a new psycopg2 connection each time it is called. Returns what each step found, as a dict keyed by the name of the step."""
    check_schema(schema)
    found = {}
    for step in STEPS:
        found[step.__name__] = step(connect, schema, say)
    return found


def clean(connect, schema=SCHEMA):
    """Drop the three tables of this lab. Nothing else."""
    check_schema(schema)
    with opened(connect, 1) as (connection,):
        cursor = connection.cursor()
        for name in TABLES:
            cursor.execute(fill(DROP_TABLE, schema, name=name))
        connection.commit()


def main(argv=None, connect=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Transactions and locks, step by step, with two connections and three small tables in the schema lab (Turn 12).")
    parser.add_argument("--clean", action="store_true", help="drop lab.tx_accounts, lab.tx_jobs and lab.tx_duty")
    args = parser.parse_args(argv)
    print(FLAGS)
    try:
        if connect is None:
            if not dbengine.database_url():
                print("DATABASE_URL is not set. Supabase: Project Settings, Database, Connection string. Put the whole text in .env as DATABASE_URL=...")
                return 2
            connect = psycopg2_lab.connect
        if args.clean:
            clean(connect)
            print("Dropped lab.tx_accounts, lab.tx_jobs and lab.tx_duty.")
            return 0
        run(connect)
        print("Done. The three tables are still there: select * from lab.tx_accounts;")
        print("Take them away again with:  python -m db.transactions_lab --clean")
    except dbengine.DatabaseError as err:
        print("PROBLEM: " + str(err))
        return 1
    except Exception as err:  # noqa: BLE001 - only a short phrase is shown: the raw text can hold the host and the user name
        print("PROBLEM: " + dbengine.describe_error(err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
