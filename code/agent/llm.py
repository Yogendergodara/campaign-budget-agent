"""LLM client layer: one OpenAI-compatible client per provider, structured output, sqlite cache, usage tracking.

The LLM only writes text and picks between tied options. Keys are read from the environment by `config` and are
never written to the cache, the usage log or the traces.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import openai
from pydantic import BaseModel, ValidationError

from agent import config
from agent.tools import record_llm_call

PROMPT_VERSION = "3"  # bump when a prompt changes, so old cached answers are not reused
_MAX_RETRIES = 5  # the SDK retries 429 and 5xx this many times before we switch provider
# gpt-oss on Groq spends hidden reasoning tokens out of max_tokens and out of the daily quota. A reply cut off while
# "thinking" comes back as a 400 json_validate_failed with nothing in it. Low effort is plenty for writing text.
_REASONING_EFFORT = {"groq": "low"}
_DAILY_QUOTA = re.compile(r"per day|\(TPD\)|\(RPD\)", re.I)  # in the 429 message when the day's quota is gone
_CHARS_PER_TOKEN = 3.0  # to estimate a prompt's size before sending it
_IMAGE_TOKENS = 800
_UNUSABLE = {401, 402, 403}  # key rejected, or no billing plan: retrying cannot help, another provider might


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """Every route that could answer is out of its daily quota. The case waits for a later run."""


class Unreachable(QuotaExhausted):
    """No route could be reached (network error after the SDK's retries). The case waits for a later run too."""


@dataclass(frozen=True)
class Reply:
    value: BaseModel
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_hit: bool
    seconds: float
    rate_limit: dict | None = None  # the provider's x-ratelimit-* response headers, when it sends them


def _seconds(text: str) -> float:
    """'1m26.4s' -> 86.4, '12.9s' -> 12.9, '250ms' -> 0.25"""
    m = re.fullmatch(r"(?:(\d+)m)?(?:([\d.]+)(ms|s))?", text.strip())
    if not m or not any(m.groups()):
        return 0.0
    return int(m[1] or 0) * 60 + float(m[2] or 0) / (1000 if m[3] == "ms" else 1)


def _model_blocked(exc: openai.APIStatusError) -> bool:
    """Groq answers 403 model_permission_blocked_org when one model is off for the organization."""
    return isinstance(exc.body, dict) and exc.body.get("code") == "model_permission_blocked_org"


def _mime(image: bytes) -> str:
    return "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def list_models(name: str) -> list[str]:
    """The model ids a provider offers (needs that provider's key)."""
    p = config.provider(name)
    if not p.api_key:
        raise LLMError(f"no API key set for {name}")
    client = openai.OpenAI(base_url=p.base_url, api_key=p.api_key, max_retries=_MAX_RETRIES)
    return sorted(m.id for m in client.models.list())


class LLM:
    def __init__(self, routes: dict[str, list[tuple[str, str]]] | None = None, clients: dict | None = None,
                 cache_path: Path | None = None, usage_path: Path | None = None):
        self.routes = routes if routes is not None else config.routes()
        if not self.routes["text"]:
            raise LLMError("no API key set: put GEMINI_LLM_API_KEY, GROQ_LLM_API_KEY or MINISTRAL_LLM_API_KEY in code/.env")
        self._clients = dict(clients or {})
        self._schema_ok: dict[tuple[str, str], bool] = defaultdict(lambda: True)  # json_schema accepted by this model?
        self._exhausted: set[tuple[str, str]] = set()  # (provider, model) whose daily quota is used up
        self._buckets: dict[tuple[str, str], dict] = {}  # last rate-limit headers per model, for pacing
        self._pace_locks: dict[tuple[str, str], threading.Lock] = defaultdict(threading.Lock)
        self.rate_limited: dict[str, int] = defaultdict(int)  # provider -> calls still 429 after the SDK's retries
        # provider (or "provider/model" for a model blocked on its own) -> HTTP status, unusable for the rest of the run
        self._unusable: dict[str, int] = {}
        self._lock = threading.Lock()
        self.run_id = uuid.uuid4().hex[:8]
        self.calls: list[dict] = []
        cache_path = cache_path or config.CACHE_DIR / "llm.sqlite"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, provider TEXT, model TEXT, "
                         "response TEXT, input_tokens INTEGER, output_tokens INTEGER)")
        self._usage_path = usage_path or config.CACHE_DIR / "usage.jsonl"

    # -- public ---------------------------------------------------------------------------------
    def structured(self, *, purpose: str, system: str, user: str, schema: type[BaseModel],
                   images: Sequence[bytes] = (), max_tokens: int = 1500, role: str = "text") -> Reply:
        """One validated, cached reply. Falls back to the next provider if one keeps returning 429.

        Calls are paced by the provider's rate-limit headers. A daily 429 stops that model for the run, and
        raises QuotaExhausted when nothing else can answer.
        """
        started = time.perf_counter()
        role = "vision" if images else role
        route = self.routes.get(role) or ([] if role == "vision" else self.routes["text"])
        if not route:
            raise LLMError(f"no {role} provider is available (its key is missing in code/.env)")
        keys = {r: self._key(*r, system, user, schema, images) for r in route}
        hit = self._lookup(keys, schema)
        if hit:
            return self._finish(purpose, hit, started, cache_hit=True)
        failure: Exception | None = None
        unreachable = False
        failures = [f"{n}: HTTP {status}" for n, status in self._unusable.items()]
        estimate = int((len(system) + len(user)) / _CHARS_PER_TOKEN) + _IMAGE_TOKENS * len(images) + max_tokens
        for name, model in (r for r in route if r[0] not in self._unusable and "/".join(r) not in self._unusable
                            and r not in self._exhausted):
            self._reserve((name, model), estimate)
            try:
                reply = self._call(name, model, system, user, schema, images, max_tokens)
            except openai.RateLimitError as exc:
                self.rate_limited[name] += 1
                failure = exc
                daily = bool(_DAILY_QUOTA.search(str(exc)))
                if daily:
                    self._exhausted.add((name, model))
                failures.append(f"{name}/{model}: daily quota used up" if daily else f"{name}: rate limited")
                continue
            except openai.APIConnectionError as exc:  # includes timeouts
                failure = exc
                unreachable = True
                failures.append(f"{name}: unreachable")
                continue
            except openai.APIStatusError as exc:
                if exc.status_code not in _UNUSABLE:
                    raise
                failure = exc
                if exc.status_code == 403 and not _model_blocked(exc):  # a network or firewall block, not the key
                    unreachable = True
                    failures.append(f"{name}: HTTP 403 (network block)")
                    continue
                blocked = f"{name}/{model}" if _model_blocked(exc) else name  # a blocked model does not kill the provider
                self._unusable[blocked] = exc.status_code
                failures.append(f"{blocked}: HTTP {exc.status_code}")
                continue
            finally:
                self._release((name, model), estimate)
            with self._lock:
                self._db.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?,?,?)", (
                    keys[(name, model)], reply.provider, reply.model, reply.value.model_dump_json(),
                    reply.input_tokens, reply.output_tokens))
                self._db.commit()
            return self._finish(purpose, reply, started, cache_hit=False)
        daily = any(r in self._exhausted for r in route)
        error = QuotaExhausted if daily else Unreachable if unreachable else LLMError
        raise error(f"no provider could answer ({'; '.join(failures)})") from failure

    # -- pacing -------------------------------------------------------------------------------------
    def _reserve(self, key: tuple[str, str], estimate: int) -> None:
        """Wait, if the last headers say this call will not fit, just long enough for the budget to refill."""
        with self._pace_locks[key]:  # a sleeping worker holds the lock, so the others queue behind it
            bucket = self._buckets.get(key)
            if bucket is None:
                return
            short = estimate - (bucket["remaining"] - bucket["inflight"])
            if short > 0:
                wait = min(max(bucket["reset_at"] - time.monotonic(), 0.0), short * 60 / bucket["limit"])
                time.sleep(wait)
                bucket["remaining"] = min(bucket["limit"], bucket["remaining"] + wait * bucket["limit"] / 60)
            bucket["inflight"] += estimate

    def _release(self, key: tuple[str, str], estimate: int) -> None:
        with self._pace_locks[key]:
            if key in self._buckets:
                self._buckets[key]["inflight"] = max(0, self._buckets[key]["inflight"] - estimate)

    def _note_limits(self, key: tuple[str, str], limits: dict | None) -> None:
        """Keep the newest x-ratelimit-* headers of a model (tokens left, per-minute limit, time to refill)."""
        if not limits or "x-ratelimit-remaining-tokens" not in limits:
            return
        with self._pace_locks[key]:
            old = self._buckets.get(key, {"inflight": 0})
            self._buckets[key] = {
                "remaining": int(limits["x-ratelimit-remaining-tokens"]), "limit": int(limits["x-ratelimit-limit-tokens"]),
                "reset_at": time.monotonic() + _seconds(limits.get("x-ratelimit-reset-tokens", "0s")),
                "inflight": old["inflight"]}

    def summary(self) -> list[dict]:
        """Per (provider, model): calls, cache hits, tokens and cost."""
        rows: dict[tuple[str, str], dict] = {}
        with self._lock:
            calls = list(self.calls)
        for c in calls:
            row = rows.setdefault((c["provider"], c["model"]), {
                "provider": c["provider"], "model": c["model"], "calls": 0, "cache_hits": 0,
                "input_tokens": 0, "output_tokens": 0})
            row["cache_hits" if c["cache_hit"] else "calls"] += 1
            row["input_tokens"] += 0 if c["cache_hit"] else c["input_tokens"]
            row["output_tokens"] += 0 if c["cache_hit"] else c["output_tokens"]
        for row in rows.values():
            row["cost_usd"] = (row["input_tokens"] * config.LLM_PRICE_IN_PER_M
                               + row["output_tokens"] * config.LLM_PRICE_OUT_PER_M) / 1_000_000
        return list(rows.values())

    # -- internals ------------------------------------------------------------------------------
    def _client(self, name: str):
        if name not in self._clients:
            p = config.provider(name)
            self._clients[name] = openai.OpenAI(base_url=p.base_url, api_key=p.api_key, max_retries=_MAX_RETRIES)
        return self._clients[name]

    @staticmethod
    def _key(name: str, model: str, system: str, user: str, schema: type[BaseModel], images: Sequence[bytes]) -> str:
        parts = [name, model, system, user, json.dumps(schema.model_json_schema(), sort_keys=True),
                 PROMPT_VERSION, *(hashlib.sha256(i).hexdigest() for i in images)]
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def _lookup(self, keys: dict[tuple[str, str], str], schema: type[BaseModel]) -> Reply | None:
        for key in keys.values():
            with self._lock:
                row = self._db.execute("SELECT provider, model, response, input_tokens, output_tokens FROM llm_cache "
                                       "WHERE key = ?", (key,)).fetchone()
            if row:
                return Reply(schema.model_validate_json(row[2]), row[0], row[1], row[3], row[4], True, 0.0)
        return None

    def _finish(self, purpose: str, reply: Reply, started: float, cache_hit: bool) -> Reply:
        reply = replace(reply, cache_hit=cache_hit, seconds=round(time.perf_counter() - started, 3))
        call = {"purpose": purpose, "provider": reply.provider, "model": reply.model,
                "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                "cache_hit": cache_hit, "seconds": reply.seconds, "rate_limit": reply.rate_limit}
        with self._lock:
            self.calls.append(call)
            with self._usage_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"run_id": self.run_id, **call}) + "\n")
        record_llm_call(call)
        return reply

    def _call(self, name: str, model: str, system: str, user: str, schema: type[BaseModel],
              images: Sequence[bytes], max_tokens: int) -> Reply:
        content: list | str = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": f"data:{_mime(i)};base64,{base64.b64encode(i).decode()}"}}
                for i in images]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        tokens_in = tokens_out = 0
        for attempt in range(2):  # the second attempt carries the validation error back to the model
            response, limits = self._complete(name, model, messages, schema, max_tokens)
            self._note_limits((name, model), limits)
            tokens_in += getattr(response.usage, "prompt_tokens", 0) or 0
            tokens_out += getattr(response.usage, "completion_tokens", 0) or 0
            text = self._text(response)
            try:
                value = schema.model_validate_json(_strip_fence(text))
                return Reply(value, name, model, tokens_in, tokens_out, False, 0.0, limits)
            except (ValidationError, ValueError) as exc:
                if attempt == 1:
                    raise LLMError(f"{name} returned invalid JSON twice: {str(exc)[:300]}") from exc
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"That reply was invalid: {str(exc)[:500]}. "
                                                         f"Reply again with valid JSON only."}]
        raise AssertionError("unreachable")

    @staticmethod
    def _extra(name: str, model: str) -> dict:
        effort = _REASONING_EFFORT.get(name)
        return {"reasoning_effort": effort} if effort and "gpt-oss" in model else {}

    def _complete(self, name: str, model: str, messages: list, schema: type[BaseModel], max_tokens: int):
        """json_schema first. A provider that rejects it is switched to json_object plus the schema in the prompt."""
        client = self._client(name).chat.completions.with_raw_response  # raw: we also want the headers
        extra = self._extra(name, model)
        if self._schema_ok[(name, model)]:
            fmt = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
            try:
                return self._parsed(client.create(model=model, messages=messages, response_format=fmt,
                                                  max_tokens=max_tokens, temperature=0, **extra))
            except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
                if isinstance(exc.body, dict) and exc.body.get("code") == "json_validate_failed":
                    raise LLMError(f"{name} could not finish a valid JSON reply within {max_tokens} tokens") from exc
                self._schema_ok[(name, model)] = False
        hint = f"Reply with one JSON object matching this JSON schema: {json.dumps(schema.model_json_schema())}"
        hinted = [{"role": "system", "content": f"{messages[0]['content']}\n\n{hint}"}, *messages[1:]]
        return self._parsed(client.create(model=model, messages=hinted, response_format={"type": "json_object"},
                                          max_tokens=max_tokens, temperature=0, **extra))

    @staticmethod
    def _parsed(raw) -> tuple:
        """(the completion, its x-ratelimit-* headers). Only those headers are kept: they hold no secrets."""
        limits = {k: v for k, v in raw.headers.items() if k.lower().startswith("x-ratelimit-")}
        return raw.parse(), limits or None

    @staticmethod
    def _text(response) -> str:
        choice = response.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMError("the model refused to answer")
        if choice.finish_reason == "content_filter":
            raise LLMError("the reply was blocked by a content filter")
        if choice.finish_reason == "length":
            raise LLMError("the reply was cut off at max_tokens")
        if not (choice.message.content or "").strip():
            raise LLMError("the model returned an empty reply")
        return choice.message.content
