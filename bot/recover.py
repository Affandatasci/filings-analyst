"""Turn 7: failure recovery in one place. What kind of failure is it, what does the visitor read, and which failures deserve a second try.

Claude calls already try again by themselves (bot/llm.py: 4 tries with waits). The search in Qdrant did not: one lost connection ended the question.
retrying() gives the search the same help, for the failures that pass by themselves (a lost connection, a time out, a restarting server).
A refused key, a missing index or a bad request are never tried again: another try cannot help and only costs time.

    from bot import recover
    search = recover.retrying(plain_search)       the same function, with up to 3 tries
    recover.kind_of(err)                          budget, claude_busy, claude_setup, search or other
    recover.visitor_text(err)                     the one plain sentence a visitor reads

The visitor never reads a key, a host name or a raw error: only the sentence of its kind. The details stay in the log.
"""
import functools
import logging
import time

from bot import llm

log = logging.getLogger(__name__)

KINDS = ("budget", "claude_busy", "claude_setup", "search", "other")
TRIES = 3  # the first search and up to 2 more
WAITS = (1.0, 3.0)  # seconds to wait before try 2 and before try 3

GENERIC = "Something went wrong on our side. Please try again later."
SAYS = {
    "budget": "The project's Claude budget is used up, so the demo is paused.",
    "claude_busy": "Claude is busy right now, so the demo could not answer. Please try again in a few minutes.",
    "claude_setup": GENERIC,  # a key or a model name that is wrong is not the visitor's to fix
    "search": "The search of the filings is not answering right now. Please try again in a few minutes.",
    "other": GENERIC,
}

# Words that mean "this may pass by itself", and words that mean "it will not". A word of the second list wins.
TRANSIENT = (
    "responsehandlingexception", "connecterror", "connecttimeout", "readtimeout", "writetimeout", "pooltimeout", "timeoutexception",
    "remoteprotocolerror", "readerror", "writeerror", "connectionerror", "connection reset", "connection aborted", "connection refused",
    "timed out", "timeout", "temporarily", "unavailable", "overloaded", "too many requests", "bad gateway", "gateway",
    " 429", " 502", " 503", " 504",
)
PERMANENT = (
    "unauthorized", "forbidden", "not found", "bad request", "wrong input", "does not exist", "doesn't exist", "dimension", "invalid",
    " 400", " 401", " 403", " 404",
)


def kind_of(err):
    """One of KINDS for an exception. Only the start of the message is read, so a key or a host further in it is never looked at."""
    if isinstance(err, llm.BudgetStop):
        return "budget"
    start = str(err).lstrip()[:60]
    if start.startswith("Claude did not answer"):
        return "claude_busy"
    if start.startswith("Claude "):
        return "claude_setup"
    if start.startswith("Qdrant search failed") or start.startswith("The pgvector search failed"):
        return "search"
    return "other"


def visitor_text(err):
    """The sentence a visitor reads for this failure (an exception, or one of KINDS)."""
    kind = err if isinstance(err, str) and err in KINDS else kind_of(err)
    return SAYS[kind]


def is_transient(err):
    """Is another try worth it? A lost connection, a time out or a server that is busy or restarting: yes. Anything else: no."""
    if isinstance(err, (llm.BudgetStop, KeyboardInterrupt, SystemExit)):
        return False
    text = str(err).lower()
    if any(word in text for word in PERMANENT):
        return False
    return isinstance(err, (ConnectionError, TimeoutError)) or any(word in text for word in TRANSIENT)


def retrying(fn, tries=None, waits=None, sleep=None):
    """fn, with a second and a third try for a failure that is worth it. The last failure, and any other failure, is raised as it was.

    tries, waits and sleep default to TRIES, WAITS and time.sleep; a test passes its own so that nothing really waits.
    """
    def call(*args, **kwargs):
        limit = TRIES if tries is None else tries
        pauses = WAITS if waits is None else waits
        pause = time.sleep if sleep is None else sleep
        attempt = 1
        while True:
            try:
                return fn(*args, **kwargs)
            except llm.BudgetStop:
                raise  # the spend fuse is never tried again, whatever the words of its message say
            except Exception as err:  # noqa: BLE001 - which failures are tried again is decided by is_transient
                if attempt >= limit or not is_transient(err):
                    raise
                wait = pauses[min(attempt - 1, len(pauses) - 1)] if pauses else 0
                log.warning(f"a search failed ({type(err).__name__}), trying again in {wait} seconds (try {attempt + 1} of {limit})")
                pause(wait)
                attempt += 1

    return functools.wraps(fn)(call)
