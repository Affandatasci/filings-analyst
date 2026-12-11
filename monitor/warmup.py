"""Turn 13: load the heavy parts once, when the public app starts, so that the first visitor does not wait.

A free Streamlit host starts the app cold. The first question then has to load the embedding model (about 130 MB, downloaded the first
time), the small spaCy model of the privacy check and the connection to Qdrant, and that takes about a minute. warm_up() does those three
things up front. The page calls it once for the whole server (st.cache_resource) behind a spinner.

It runs only when config.WARM_UP is true, that is, when the Secrets box of the app holds  WARM_UP = "1" . So your laptop and the tests never
load a model or download anything because of this file. Nothing here calls Claude and nothing here costs money.
A step that fails is reported and skipped, and warm_up never raises: the app then starts as it did before, only slower at the first question.
Every step prints one line, so the log of the app (Manage app, on Streamlit) shows what happened.
"""
import time

import config


def _embedding_model():
    """Load the embedding model of the search by embedding one short text. The first time on a host this downloads the model."""
    from ingest import embed

    embed.embed_texts(["warm up"])
    return "loaded " + str(config.EMBED_MODEL)


def _privacy_check():
    """Load Presidio and the small spaCy model. When they are missing the pattern layers stay on, so that is a note and not a failure."""
    from security import pii

    ready, why = pii.presidio_status()
    return "ready" if ready else "off, the pattern layers stay on (" + why + ")"


def _qdrant():
    """One read of the list of collections, to open the connection. It writes nothing and asks Claude nothing."""
    if not (getattr(config, "QDRANT_URL", None) and getattr(config, "QDRANT_API_KEY", None)):
        return "skipped, no Qdrant keys"
    from retrieval import search

    search.get_client().get_collections()
    return "connected"


STEPS = (("embedding model", _embedding_model), ("privacy check", _privacy_check), ("Qdrant", _qdrant))


def warm_up(steps=None):
    """Run every step. Returns a list of {"step", "ok", "seconds", "note"}. It never raises."""
    results = []
    for name, step in STEPS if steps is None else steps:
        started = time.time()
        try:
            note, ok = step(), True
        except Exception as err:  # noqa: BLE001 - a failed step must not stop the app from starting
            note, ok = f"{type(err).__name__}: {str(err)[:120]}", False
        seconds = round(time.time() - started, 1)
        print(f"warm-up: {name}: {'ok' if ok else 'FAILED'} in {seconds} s ({note})", flush=True)
        results.append({"step": name, "ok": ok, "seconds": seconds, "note": note})
    return results
