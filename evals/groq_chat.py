"""Turn 6: one careful way to call a free Groq model many times (for DeepEval and RAGAS, which make 5 to 10 calls for one answer).

It reuses the plumbing of evals\\judge.py (the key, the Groq address, the waits after a busy reply) and adds what a long run needs:
    a cache      every finished call is kept in data\\cache\\framework_cache.jsonl (that folder is kept out of Git), so a run that stops can be started
                 again and no finished call is made twice
    a pause      at least PAUSE_SECONDS between two calls, because the free plan allows only a few calls and a few thousand words a minute
    a plain stop the free plan also has a limit for a whole day. When Groq says so, GroqLimit carries a plain message and the run stops with its work saved
Nothing here costs Claude cents. Send only public filings and fake files to a free service, never client data.
"""
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import config
from evals import judge as judges

PAUSE_SECONDS = 2.5  # between two calls (the free plan: about 30 calls a minute at most)
MINUTE_WAIT = 65  # one longer wait when Groq still says "too many calls" after the short waits
MAX_TOKENS = 1500
CACHE_VERSION = "framework_v1"
SYSTEM_TEXT = "You are a careful, literal assistant. Follow the instructions exactly."
SYSTEM_JSON = "You are a careful, literal assistant. Follow the instructions exactly. Reply with one JSON object and nothing else: no text before or after it, no code fence."
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class GroqLimit(RuntimeError):
    """Groq will not answer more for now. The message says it in plain words, and that the finished calls are saved."""


def extract_json(text):
    """The JSON object inside a reply: a plain object, one in a code fence, or one with words around it. Raises ValueError when there is none."""
    text = THINK.sub("", str(text)).strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("the reply holds no JSON object")


def schema_instruction(schema):
    """The sentence that tells the model which JSON to write. schema is a pydantic model class."""
    return "\n\nWrite your whole reply as one JSON object that follows this JSON schema:\n" + json.dumps(schema.model_json_schema(), separators=(",", ":"))


def cache_path():
    return Path(config.DATA_DIR) / "cache" / "framework_cache.jsonl"


class GroqChat:
    """Calls to one Groq model. post_fn and sleep are for tests: post_fn(url, headers, body, service) returns the reply as a dict."""

    def __init__(self, model=None, post_fn=None, sleep=time.sleep, cache=None, pause=PAUSE_SECONDS, clock=time.monotonic):
        self.model = model or judges.GROQ_MODEL
        self.post_fn, self.sleep, self.pause, self.clock = post_fn, sleep, pause, clock
        self.cache = cache if cache is not None else judges.JsonlCache(cache_path())
        self.calls, self.cached, self.tokens_in, self.tokens_out = 0, 0, 0, 0
        self._last = None
        self._error_body = ""

    # ---------- one call ----------

    def _opener(self, request, timeout=60):
        """urlopen that keeps the text of an error reply, so a limit for the whole day can be told from a limit for one minute."""
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as err:
            try:
                self._error_body = err.read().decode("utf-8", "replace")[:800]
            except Exception:  # noqa: BLE001 - the text is only a hint
                self._error_body = ""
            raise

    def _send(self, body):
        headers = {"Authorization": "Bearer " + judges._key("GROQ_API_KEY")}
        if self.post_fn:
            return self.post_fn(judges.GROQ_URL, headers, body, "Groq")
        return judges.post_json(judges.GROQ_URL, headers, body, "Groq", opener=self._opener, sleep=self.sleep)

    def _post(self, system, user, max_tokens):
        body = {
            "model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0,
        }
        for attempt in (1, 2):
            if self._last is not None:
                wait = self.pause - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._error_body = ""
            try:
                data = self._send(body)
            except judges.JudgeError as err:
                self._last = self.clock()
                if "429" not in str(err):
                    raise
                if "per day" in self._error_body.lower() or attempt == 2:
                    raise GroqLimit(
                        "Groq says too many calls. The free plan has a limit for each day (and for each minute): run the same command again later, "
                        "tomorrow if needed. Every finished call is saved in data\\cache, so nothing is made twice and no Claude cents are used."
                    ) from err
                self.sleep(MINUTE_WAIT)  # one longer wait, then one more try
                continue
            self._last = self.clock()
            self.calls += 1
            usage = data.get("usage") or {}
            self.tokens_in += int(usage.get("prompt_tokens", 0))
            self.tokens_out += int(usage.get("completion_tokens", 0))
            try:
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as err:
                raise judges.JudgeError("Groq gave no answer (the reply was empty).") from err
        raise GroqLimit("Groq did not answer.")  # not reached

    def complete(self, system, user, check=None, max_tokens=MAX_TOKENS):
        """The reply text for one prompt. check(text) may raise ValueError: such a reply is not kept in the cache, so a later run asks again."""
        key = hashlib.sha256(json.dumps([CACHE_VERSION, self.model, system, user, max_tokens]).encode("utf-8")).hexdigest()
        kept = self.cache.get(key)
        if kept is not None:
            self.cached += 1
            return kept["text"]
        text = self._post(system, user, max_tokens)
        if check is not None:
            check(text)
        self.cache.put(key, {"text": text})
        return text

    # ---------- what the two frameworks ask for ----------

    def text(self, prompt):
        """A plain text reply."""
        return self.complete(SYSTEM_TEXT, prompt)

    def structured(self, prompt, model_class):
        """A reply as an instance of model_class (a pydantic class). One second try with a reminder if the first reply does not fit."""
        user = prompt + schema_instruction(model_class)
        reminder = "\n\nYour last reply was not one JSON object that follows the schema. Reply again with the JSON object only."
        problem = None
        for extra in ("", reminder):
            try:
                text = self.complete(SYSTEM_JSON, user + extra, check=lambda reply: model_class.model_validate(extract_json(reply)))
                return model_class.model_validate(extract_json(text))
            except ValueError as err:  # includes pydantic's ValidationError
                problem = err
        raise judges.JudgeError(f"The Groq model {self.model} twice gave a reply that does not fit {model_class.__name__}: {str(problem)[:160]}")
