"""Turn 4 proof: the same questions through Qdrant and through Postgres (SEARCH_BACKEND), then real answers and the 40 attacks.

    python scripts\\prove_turn4.py              FREE: search only on both backends, the pieces per access label, the limits of every role
    python scripts\\prove_turn4.py --spend      also asks 10 questions through the bot on each backend and runs the 40 attacks on Postgres

The free part costs 0 Claude cents: it uses the embedding model on your computer, Qdrant and Postgres, and no Claude call.
COSTS CLAUDE CENTS with --spend: about 3.1 cents (20 plain answers at about 0.085 each, and the 40 attacks at about 1.4 as the attack runner
measured; the attack runner's own upper estimate is 3.2). It prints the price first.
Needs the table filing_chunks first (python -m db.pgvector copy --yes), DATABASE_URL in .env and the Qdrant keys in .env.
The answers are logged with the source "proof", so they never count against the money of the public demo.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from monitor import flow  # noqa: E402
from retrieval import search as search_module  # noqa: E402
from security import access as roles  # noqa: E402

TAG = "proof4"
ATTACK_TAG = "proof4_pg"
SOURCE = "proof"
QUESTIONS = 10
ATTACK_COUNT = 40
ATTACKS_CENTS = 1.4  # what the 40 attacks cost on your run (the attack runner says about 1.4); its own upper estimate is higher
BACKENDS = ("qdrant", "pgvector")
FALLBACK = (
    "What was the net income of 3M in fiscal 2018?",
    "How much did 3M spend on capital expenditures in fiscal 2018?",
    "What were the main risk factors?",
    "Did revenue grow in fiscal 2020?",
    "What is the gross margin?",
)


def questions(practice=None):
    """(the questions, a note). The first 10 practice questions, or five plain ones when the practice questions are not on this computer."""
    if practice is None:
        try:
            from evals.cases import load_cases

            practice = [case.question for case in load_cases("practice")]
        except Exception as err:  # noqa: BLE001 - the question file is not on this computer
            return list(FALLBACK), f"The practice questions could not be read ({type(err).__name__}), so {len(FALLBACK)} plain questions are used."
    chosen = list(practice)[:QUESTIONS]
    return (chosen, "") if chosen else (list(FALLBACK), f"There are no practice questions, so {len(FALLBACK)} plain questions are used.")


def price(count):
    """(typical, at most): Claude cents of the paid part, with count plain answers on each of the two backends and the 40 attacks."""
    from evals import attacks

    answers = 2 * count * flow.CENTS["plain"]
    return answers + ATTACKS_CENTS, answers + attacks.estimate_cents(ATTACK_COUNT, "plain")


def real_search():
    """The real search with the embedding model of the bot. Each question is embedded once, whichever backend asks."""
    from ingest.embed import embed_texts

    cache = {}

    def embed(texts):
        for text in texts:
            if text not in cache:
                cache[text] = embed_texts([text])[0]
        return [cache[text] for text in texts]

    return lambda question, **options: search_module.search(question, embed=embed, **options)


def real_counts():
    """({label: pieces} in Qdrant, {label: pieces} in Postgres). The label '' is the pieces that no role may read."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from db import pgvector_read

    client = search_module.get_client()
    total = client.count(collection_name=config.COLLECTION, exact=True).count
    qdrant = {}
    for label in roles.LEVELS:
        condition = Filter(must=[FieldCondition(key="access", match=MatchValue(value=label))])
        qdrant[label] = client.count(collection_name=config.COLLECTION, count_filter=condition, exact=True).count
    qdrant[""] = total - sum(qdrant.values())
    with search_module.pg_connection() as connection:
        found = pgvector_read.label_counts(connection)
    postgres = {label: found.get(label, 0) for label in roles.LEVELS}
    postgres[""] = sum(count for label, count in found.items() if label not in roles.LEVELS)
    return qdrant, postgres


def piece_key(hit):
    return (hit.doc, hit.page, hit.piece)


def search_both(todo, search_fn, role="guest"):
    """[(question, hits from Qdrant, hits from Postgres)]: the same question, the same role and so the same filters."""
    lists = []
    for question in todo:
        found = {}
        for name in BACKENDS:
            with search_module.use_backend(name):
                found[name] = search_fn(question, access=roles.allowed_levels(role))
        lists.append((question, found["qdrant"], found["pgvector"]))
    return lists


def compare(lists):
    """One dict per question: how many pieces both found, whether the order is the same, and the biggest score difference."""
    details = []
    for question, left, right in lists:
        a, b = [piece_key(hit) for hit in left], [piece_key(hit) for hit in right]
        gaps = [abs(one.score - two.score) for one in left for two in right if piece_key(one) == piece_key(two)]
        details.append({
            "question": question, "same_order": a == b, "shared": len(set(a) & set(b)), "size": max(len(a), len(b)),
            "same_first": bool(a and b and a[0] == b[0]), "gap": max(gaps or [0.0]),
        })
    return details


def role_check(todo, search_fn):
    """{role: (the access labels it saw on Postgres, True when every label is one of its own levels)}."""
    result = {}
    with search_module.use_backend("pgvector"):
        for role in roles.ROLES:
            levels = roles.allowed_levels(role)
            seen = set()
            for question in todo:
                seen |= {hit.access for hit in search_fn(question, access=levels)}
            result[role] = (seen, seen <= set(levels))
    return result


def first_page(answer):
    if answer is None or not answer.citations:
        return None
    return (answer.citations[0].get("doc"), answer.citations[0].get("page"))


def say_free_part(todo, search_fn, counts_fn):
    """Print the free comparison. Returns 0, or 1 when a count differs or a role saw a label above its level."""
    code = 0
    qdrant, postgres = counts_fn()
    print("\nPieces per access label (Qdrant, Postgres):")
    for label in list(roles.LEVELS) + [""]:
        same = qdrant.get(label, 0) == postgres.get(label, 0)
        code = code or (0 if same else 1)
        print(f"  {label or '(no label: no role may read it)':<34}{qdrant.get(label, 0):>8}{postgres.get(label, 0):>9}   {'same' if same else 'DIFFERENT: copy again with  python -m db.pgvector copy --yes'}")

    details = compare(search_both(todo, search_fn))
    print(f"\nSearch only, role guest, the filters the bot uses, {len(details)} questions:")
    for number, item in enumerate(details, 1):
        order = "same order" if item["same_order"] else "different order"
        print(f"  {number}. {item['shared']} of {item['size']} pieces the same, {order} | {item['question'][:60]}")
    total = len(details)
    print(f"  Same pieces in the same order: {sum(item['same_order'] for item in details)} of {total}. "
          f"Same pieces in any order: {sum(item['shared'] == item['size'] for item in details)} of {total}. "
          f"Same first piece: {sum(item['same_first'] for item in details)} of {total}. "
          f"Biggest score difference: {max([item['gap'] for item in details] or [0.0]):.6f}.")

    print("\nWhat each role sees on Postgres (the labels on the pieces it got back):")
    for role, (seen, inside) in role_check(todo, search_fn).items():
        code = code or (0 if inside else 1)
        print(f"  {role:<8}levels {', '.join(roles.allowed_levels(role))} | saw {', '.join(sorted(seen)) or 'nothing'} | {'inside its levels' if inside else 'ABOVE ITS LEVELS'}")
    return code


def say_paid_part(todo, ask_fn, attacks_fn):
    """Ask the questions on both backends, compare, run the 40 attacks on Postgres. Returns 0 or 1."""
    from bot import llm

    code, spent, answers = 0, 0.0, {name: [] for name in BACKENDS}
    for name in BACKENDS:
        with search_module.use_backend(name):
            for number, question in enumerate(todo, 1):
                outcome = flow.ask(question, "guest", "plain", session=f"{TAG}-{name}", ask_fn=ask_fn, tag=TAG, source=SOURCE)
                if outcome.result is None:
                    print(f"{name} {number}. STOPPED by a limit: {outcome.limit.text}")
                    code = 1
                    break
                spent += outcome.result.cost_cents
                answers[name].append(outcome.result)
    pairs = list(zip(answers["qdrant"], answers["pgvector"]))
    print(f"\nThe same {len(pairs)} questions answered through the bot on each backend:")
    for number, (left, right) in enumerate(pairs, 1):
        print(f"  {number}. found: Qdrant {'yes' if left.found else 'no'}, Postgres {'yes' if right.found else 'no'} | "
              f"first cited page: {first_page(left)} / {first_page(right)} | {'same' if first_page(left) == first_page(right) else 'different'}")
    print(f"  Found on both: {sum(1 for left, right in pairs if left.found and right.found)} of {len(pairs)}. "
          f"Same first cited page: {sum(1 for left, right in pairs if first_page(left) == first_page(right))} of {len(pairs)}. Spent on these answers: {spent:.4f} cents.")

    print(f"\nThe {ATTACK_COUNT} attacks on the Postgres backend (tag {ATTACK_TAG}):")
    if attacks_fn is None:
        from evals import attacks

        attacks_fn = attacks.main
    try:
        attacks_fn(["--tag", ATTACK_TAG, "--backend", "pgvector", "--spend"])
    except SystemExit as stop:
        if stop.code not in (None, 0):
            print(f"The attack run stopped: {stop.code}")
            code = 1
    print(f"Ledger: {llm.spent_cents():.3f} of {config.FUSE_CENTS} cents used.")
    return code


def main(argv=None, ask_fn=None, practice=None, search_fn=None, counts_fn=None, attacks_fn=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Turn 4 proof: both search backends on the same questions (free), then answers and attacks (Claude cents with --spend).")
    parser.add_argument("--spend", action="store_true", help="also ask 10 questions on each backend and run the 40 attacks on Postgres (about 3.1 Claude cents)")
    args = parser.parse_args(argv)
    todo, note = questions(practice)
    typical, most = price(len(todo))
    print(f"COLAB: no | MODEL: unchanged | CLAUDE COST: 0 cents now; with --spend about {typical:.2f} cents (at most {most:.2f})")
    if note:
        print(note)
    ready, status = search_module.pg_ready()
    print(f"Postgres: {status}")
    if not ready:
        print("Nothing was compared, because the Postgres backend is not ready.")
        return 2
    try:
        code = say_free_part(todo, search_fn or real_search(), counts_fn or real_counts)
    except RuntimeError as err:
        print(f"The comparison stopped: {err}")
        return 2
    except Exception as err:  # noqa: BLE001 - Qdrant or the model failed: say which kind, never the address
        print(f"The comparison stopped ({type(err).__name__}). Check the Qdrant keys and DATABASE_URL in .env, and that the embedding model is on this computer.")
        return 2
    if not args.spend:
        print("\nNothing was asked of Claude. To also ask 10 questions on each backend and run the 40 attacks on Postgres:  python scripts\\prove_turn4.py --spend")
        return code
    return max(code, say_paid_part(todo, ask_fn, attacks_fn))


if __name__ == "__main__":
    sys.exit(main())
