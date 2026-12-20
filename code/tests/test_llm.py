import json

import openai
import pytest
from pydantic import BaseModel

from agent import config
from agent.llm import LLM, LLMError
from conftest import make_llm
from fakes import FakeClient, api_error, reply


class Answer(BaseModel):
    text: str


GOOD = json.dumps({"text": "hi"})


def ask(llm, **kw):
    return llm.structured(purpose="t", system="sys", user="usr", schema=Answer, **kw)


def test_second_identical_call_is_a_cache_hit(llm_env):
    client = FakeClient(lambda kw: GOOD)
    llm = make_llm(llm_env, mistral=client)
    first, second = ask(llm), ask(llm)
    assert (first.cache_hit, second.cache_hit) == (False, True) and second.value.text == "hi"
    assert len(client.calls) == 1
    (row,) = llm.summary()
    assert (row["calls"], row["cache_hits"], row["input_tokens"], row["output_tokens"]) == (1, 1, 10, 5)


def test_cache_key_depends_on_the_prompt_and_the_model(llm_env):
    client = FakeClient(lambda kw: GOOD)
    llm = make_llm(llm_env, mistral=client)
    ask(llm)
    llm.structured(purpose="t", system="sys", user="another", schema=Answer)
    other_model = make_llm(llm_env, mistral=client)  # same provider, different model id: a different cache key
    other_model.routes["text"] = [("mistral", "text-other")]
    ask(other_model)
    assert len(client.calls) == 3


def test_json_schema_is_tried_first_then_json_object_for_a_provider_that_rejects_it(llm_env):
    def handler(kw):
        return api_error(openai.BadRequestError, 400) if kw["response_format"]["type"] == "json_schema" else GOOD
    client = FakeClient(handler)
    llm = make_llm(llm_env, mistral=client)
    assert ask(llm).value.text == "hi"
    assert [c["response_format"]["type"] for c in client.calls] == ["json_schema", "json_object"]
    assert "JSON schema" in client.calls[1]["messages"][0]["content"]
    llm.structured(purpose="t", system="sys", user="second", schema=Answer)
    assert [c["response_format"]["type"] for c in client.calls[2:]] == ["json_object"]  # remembered


def test_invalid_json_gets_one_retry_with_the_error(llm_env):
    replies = iter(["not json", GOOD])
    client = FakeClient(lambda kw: next(replies))
    assert ask(make_llm(llm_env, mistral=client)).value.text == "hi"
    assert "invalid" in client.calls[1]["messages"][-1]["content"]
    bad = FakeClient(lambda kw: "still not json")
    with pytest.raises(LLMError, match="invalid JSON twice"):
        make_llm(llm_env, mistral=bad).structured(purpose="t", system="sys", user="a different prompt", schema=Answer)


@pytest.mark.parametrize("out, message", [
    (reply(GOOD, refusal="no"), "refused"), (reply(""), "empty"), (reply(GOOD, finish="length"), "cut off"),
    (reply(GOOD, finish="content_filter"), "content filter")])
def test_refusals_empty_and_truncated_replies_are_errors(llm_env, out, message):
    with pytest.raises(LLMError, match=message):
        ask(make_llm(llm_env, mistral=FakeClient(lambda kw: out)))


def test_a_rate_limited_provider_hands_the_call_to_the_other_one(llm_env):
    limited = FakeClient(lambda kw: api_error(openai.RateLimitError, 429))
    other = FakeClient(lambda kw: GOOD)
    llm = make_llm(llm_env, groq=limited, mistral=other)
    first = ask(llm)
    assert (first.provider, first.model, first.cache_hit) == ("mistral", "text-mistral", False)
    again = ask(llm)  # found in the cache under the provider that answered: no call to either
    assert again.cache_hit and (len(limited.calls), len(other.calls)) == (1, 1)
    assert [r["provider"] for r in llm.summary()] == ["mistral"]


def test_every_provider_rate_limited_is_an_error(llm_env):
    llm = make_llm(llm_env, mistral=FakeClient(lambda kw: api_error(openai.RateLimitError, 429)))
    with pytest.raises(LLMError, match="rate limited"):
        ask(llm)


def test_images_go_as_data_urls_and_use_the_vision_model(llm_env):
    client = FakeClient(lambda kw: GOOD)
    ask(make_llm(llm_env, mistral=client), images=[b"\xff\xd8jpegbytes"])
    call = client.calls[0]
    assert call["model"] == "vision-mistral"
    parts = call["messages"][1]["content"]
    assert parts[0]["type"] == "text" and parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_vision_without_a_vision_provider_is_an_error_not_a_crash(llm_env):
    from agent.llm import LLM
    text_only = LLM(routes={"text": [("groq", "m")], "vision": []}, clients={"groq": FakeClient(lambda kw: GOOD)},
                    cache_path=llm_env / "c.sqlite", usage_path=llm_env / "u.jsonl")
    assert ask(text_only).value.text == "hi"
    with pytest.raises(LLMError, match="no vision provider"):
        ask(text_only, images=[b"\xff\xd8x"])


def test_keys_never_reach_the_cache_or_the_usage_log(llm_env):
    llm = make_llm(llm_env, mistral=FakeClient(lambda kw: GOOD))
    ask(llm)
    for path in (llm_env / "cache" / "llm.sqlite", llm_env / "cache" / "usage.jsonl"):
        assert b"test-key" not in path.read_bytes()
    assert set(llm.calls[0]) == {"purpose", "provider", "model", "input_tokens", "output_tokens", "cache_hit", "seconds",
                                 "rate_limit"}


def test_default_routing_is_groq_for_text_with_mistral_as_fallback_and_for_vision(llm_env):
    routes = config.routes()
    assert routes["text"] == [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b"), ("mistral", "mistral-small-latest")]
    assert routes["vision"] == [("mistral", "mistral-small-latest")]
    assert routes["text_light"] == [("groq", "openai/gpt-oss-20b")]  # the small model has its own quota and no other fallback


def test_a_provider_without_a_key_is_left_out_of_every_route(llm_env, monkeypatch):
    monkeypatch.setenv("GROQ_LLM_API_KEY", "")
    routes = config.routes()
    assert (routes["text"], routes["vision"]) == ([("mistral", "mistral-small-latest")], [("mistral", "mistral-small-latest")])
    assert routes["text_light"] == []  # the light role needs the text provider's key
    monkeypatch.setenv("GROQ_LLM_API_KEY", "k")
    monkeypatch.setenv("MINISTRAL_LLM_API_KEY", "")
    routes = config.routes()
    assert (routes["text"], routes["vision"]) == ([("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b")], [])  # no vision: media is skipped


def test_routing_can_be_overridden_and_checks_provider_names(llm_env, monkeypatch):
    monkeypatch.setenv("LLM_TEXT_PROVIDER", "mistral")
    monkeypatch.setenv("LLM_TEXT_MODEL", "other-text")
    assert config.routes()["text"] == [("mistral", "other-text"), ("groq", "openai/gpt-oss-120b"),
                                       ("groq", "openai/gpt-oss-20b"), ("mistral", "mistral-small-latest")]
    monkeypatch.setenv("LLM_VISION_PROVIDER", "other")
    with pytest.raises(ValueError, match="unknown LLM provider"):
        config.routes()


def test_gemini_first_keeps_groq_and_mistral_as_fallbacks(llm_env, monkeypatch):
    monkeypatch.setenv("GEMINI_LLM_API_KEY", "test-key-gemini")
    monkeypatch.setenv("LLM_TEXT_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_TEXT_MODEL", "gem-text")
    monkeypatch.setenv("LLM_VISION_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_VISION_MODEL", "gem-vision")
    routes = config.routes()
    assert routes["text"] == [("gemini", "gem-text"), ("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b"),
                              ("mistral", "mistral-small-latest")]
    assert routes["vision"] == [("gemini", "gem-vision"), ("mistral", "mistral-small-latest")]
    monkeypatch.setenv("GEMINI_LLM_API_KEY", "")  # no Gemini key: the fallbacks alone remain
    assert config.routes()["text"] == [
        ("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b"), ("mistral", "mistral-small-latest")]


def test_no_key_means_no_llm(monkeypatch):
    monkeypatch.setenv("MINISTRAL_LLM_API_KEY", "")
    monkeypatch.setenv("GROQ_LLM_API_KEY", "")
    monkeypatch.setenv("GEMINI_LLM_API_KEY", "")
    with pytest.raises(LLMError, match="no API key"):
        LLM()


def test_base_urls_are_the_documented_ones():
    assert config.provider("mistral").base_url == "https://api.mistral.ai/v1"
    assert config.provider("groq").base_url == "https://api.groq.com/openai/v1"
    assert config.provider("gemini").base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"


@pytest.mark.parametrize("status, cls", [(402, openai.APIStatusError), (401, openai.AuthenticationError)])
def test_a_provider_with_no_billing_or_a_rejected_key_is_skipped_for_the_rest_of_the_run(llm_env, status, cls):
    dead = FakeClient(lambda kw: api_error(cls, status))
    other = FakeClient(lambda kw: GOOD)
    llm = make_llm(llm_env, mistral=dead, groq=other)
    assert ask(llm).provider == "groq"
    llm.structured(purpose="t", system="sys", user="a second prompt", schema=Answer)
    assert len(dead.calls) == 1 and len(other.calls) == 2  # the dead provider was not asked again


def test_when_every_provider_is_unusable_the_error_names_the_status_and_asks_nothing_more(llm_env):
    dead = FakeClient(lambda kw: api_error(openai.APIStatusError, 402))
    llm = make_llm(llm_env, mistral=dead)
    with pytest.raises(LLMError, match=r"mistral: HTTP 402"):
        ask(llm)
    with pytest.raises(LLMError, match=r"mistral: HTTP 402"):
        llm.structured(purpose="t", system="sys", user="again", schema=Answer)
    assert len(dead.calls) == 1


def test_other_http_errors_are_not_swallowed(llm_env):
    broken = FakeClient(lambda kw: api_error(openai.InternalServerError, 500))
    with pytest.raises(openai.InternalServerError):
        ask(make_llm(llm_env, mistral=broken))


def test_only_the_ratelimit_headers_are_kept_and_reach_the_usage_log(llm_env):
    client = FakeClient(lambda kw: GOOD)
    llm = make_llm(llm_env, groq=client)
    live = ask(llm)
    assert live.rate_limit == {"x-ratelimit-remaining-tokens": "5000", "x-ratelimit-limit-tokens": "8000"}
    cached = ask(llm)
    assert cached.cache_hit and cached.rate_limit is None
    lines = [json.loads(x) for x in (llm_env / "cache" / "usage.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["rate_limit"]["x-ratelimit-remaining-tokens"] == "5000" and "content-type" not in str(lines[0])
    assert lines[1]["rate_limit"] is None


def test_rate_limited_calls_are_counted_per_provider(llm_env):
    limited = FakeClient(lambda kw: api_error(openai.RateLimitError, 429))
    llm = make_llm(llm_env, groq=limited, mistral=FakeClient(lambda kw: GOOD))
    ask(llm)
    llm.structured(purpose="t", system="sys", user="another", schema=Answer)
    assert dict(llm.rate_limited) == {"groq": 2}


def test_gpt_oss_on_groq_is_asked_for_low_reasoning_effort_and_other_models_are_not(llm_env):
    groq = FakeClient(lambda kw: GOOD)
    other = FakeClient(lambda kw: GOOD)
    from agent.llm import LLM
    llm = LLM(routes={"text": [("groq", "openai/gpt-oss-120b"), ("groq", "qwen/qwen3.8-27b")], "vision": []},
              clients={"groq": groq}, cache_path=llm_env / "c.sqlite", usage_path=llm_env / "u.jsonl")
    ask(llm)
    assert groq.calls[0]["reasoning_effort"] == "low"
    llm.routes["text"] = [("groq", "qwen/qwen3.8-27b")]
    llm.structured(purpose="t", system="sys", user="other model", schema=Answer)
    assert "reasoning_effort" not in groq.calls[1]
    llm.routes["text"] = [("mistral", "mistral-small-latest")]
    llm._clients["mistral"] = other
    llm.structured(purpose="t", system="sys", user="other provider", schema=Answer)
    assert "reasoning_effort" not in other.calls[0]


def test_json_validate_failed_is_a_generation_failure_not_a_missing_feature(llm_env):
    """Groq answers a reply cut off by reasoning with 400 json_validate_failed. json_schema must stay on."""
    def handler(kw):
        error = api_error(openai.BadRequestError, 400)
        error.body = {"code": "json_validate_failed", "failed_generation": ""}
        return error
    client = FakeClient(handler)
    llm = make_llm(llm_env, groq=client)
    with pytest.raises(LLMError, match="valid JSON reply"):
        ask(llm)
    assert [c["response_format"]["type"] for c in client.calls] == ["json_schema"]  # no switch to json_object
    assert llm._schema_ok[("groq", "text-groq")] is True


def test_other_bad_requests_still_fall_back_to_json_object(llm_env):
    def handler(kw):
        if kw["response_format"]["type"] == "json_schema":
            error = api_error(openai.BadRequestError, 400)
            error.body = {"code": "something_else"}
            return error
        return GOOD
    client = FakeClient(handler)
    assert ask(make_llm(llm_env, groq=client)).value.text == "hi"
    assert [c["response_format"]["type"] for c in client.calls] == ["json_schema", "json_object"]


def test_a_network_block_403_is_not_a_dead_key_the_case_is_left_for_a_later_run(llm_env):
    state = {"blocked": True}
    client = FakeClient(lambda kw: api_error(openai.PermissionDeniedError, 403, "Access denied. Check your network settings")
                        if state["blocked"] else GOOD)
    llm = make_llm(llm_env, groq=client)
    from agent.llm import Unreachable
    with pytest.raises(Unreachable):                    # pending, so the runner does not use the template
        ask(llm)
    state["blocked"] = False
    assert ask(llm).provider == "groq" and "groq" not in llm._unusable   # the provider is asked again


def test_a_model_blocked_for_the_organization_does_not_kill_the_provider(llm_env):
    def handler(kw):
        if kw["model"] == "vision-groq":
            error = api_error(openai.PermissionDeniedError, 403)
            error.body = {"code": "model_permission_blocked_org"}
            return error
        return GOOD
    client = FakeClient(handler)
    llm = make_llm(llm_env, groq=client)
    with pytest.raises(LLMError, match="groq/vision-groq: HTTP 403"):
        ask(llm, images=[b"\xff\xd8x"])
    assert ask(llm).provider == "groq"  # the text model of the same provider still works
    assert "groq" not in llm._unusable and "groq/vision-groq" in llm._unusable


# --- pacing by the rate-limit headers, daily quotas, roles ------------------------------------------
DAILY = ("Error code: 429 - Rate limit reached for model `m` on tokens per day (TPD): Limit 200000, Used 199990, "
         "Requested 2500. Please try again in 15m1s.")
PER_MINUTE = "Error code: 429 - Rate limit reached for model `m` on tokens per minute (TPM): Limit 8000, Used 7900"


def limits(remaining, reset="30s", limit=8000):
    return {"x-ratelimit-remaining-tokens": str(remaining), "x-ratelimit-limit-tokens": str(limit),
            "x-ratelimit-reset-tokens": reset}


def test_a_call_that_will_not_fit_waits_only_as_long_as_the_budget_needs(llm_env, monkeypatch):
    from agent import llm as llm_module
    sleeps = []
    monkeypatch.setattr(llm_module.time, "sleep", sleeps.append)
    client = FakeClient(lambda kw: GOOD)
    client.headers = limits(remaining=400, reset="45s")
    llm = make_llm(llm_env, groq=client)
    ask(llm, max_tokens=1000)                      # first call: nothing known yet, no wait
    assert sleeps == []
    llm.structured(purpose="t", system="sys", user="second", schema=Answer, max_tokens=1000)
    (wait,) = sleeps
    assert 0 < wait <= 45 and wait == pytest.approx((1000 + 12 - 400) * 60 / 8000, abs=0.5)  # refill rate: 8000 tokens a minute


def test_no_wait_when_the_budget_has_room_and_two_workers_do_not_double_book_it(llm_env, monkeypatch):
    from agent import llm as llm_module
    sleeps = []
    monkeypatch.setattr(llm_module.time, "sleep", sleeps.append)
    client = FakeClient(lambda kw: GOOD)
    client.headers = limits(remaining=7000)
    llm = make_llm(llm_env, groq=client)
    ask(llm, max_tokens=500)
    llm.structured(purpose="t", system="sys", user="second", schema=Answer, max_tokens=500)
    assert sleeps == []
    key = ("groq", "text-groq")
    llm._buckets[key]["inflight"] = 6800            # another worker's call is still in flight
    llm.structured(purpose="t", system="sys", user="third", schema=Answer, max_tokens=500)
    assert len(sleeps) == 1


def test_pacing_state_is_kept_per_model(llm_env, monkeypatch):
    from agent import llm as llm_module
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: pytest.fail("must not wait"))
    client = FakeClient(lambda kw: GOOD)
    client.headers = limits(remaining=10)
    llm = make_llm(llm_env, groq=client)
    ask(llm, max_tokens=100)
    llm.routes["text"] = [("groq", "another-model")]    # another model has its own budget: no wait
    llm.structured(purpose="t", system="sys", user="x", schema=Answer, max_tokens=100)


def test_the_header_formats_are_parsed():
    from agent.llm import _seconds
    assert (_seconds("12.9s"), _seconds("1m26.4s"), _seconds("250ms"), _seconds("2m"), _seconds("")) == (12.9, 86.4, 0.25, 120.0, 0.0)


def test_a_daily_quota_stops_that_model_cleanly_and_is_not_asked_again(llm_env):
    from agent.llm import QuotaExhausted
    client = FakeClient(lambda kw: api_error(openai.RateLimitError, 429, DAILY))
    llm = make_llm(llm_env, groq=client)
    with pytest.raises(QuotaExhausted, match="daily quota used up"):
        ask(llm)
    with pytest.raises(QuotaExhausted):
        llm.structured(purpose="t", system="sys", user="again", schema=Answer)
    assert len(client.calls) == 1 and ("groq", "text-groq") in llm._exhausted


def test_a_daily_quota_hands_over_to_a_provider_that_still_has_room(llm_env):
    limited = FakeClient(lambda kw: api_error(openai.RateLimitError, 429, DAILY))
    llm = make_llm(llm_env, groq=limited, mistral=FakeClient(lambda kw: GOOD))
    assert ask(llm).provider == "mistral"


def test_a_per_minute_429_is_not_a_daily_stop(llm_env):
    from agent.llm import QuotaExhausted
    client = FakeClient(lambda kw: api_error(openai.RateLimitError, 429, PER_MINUTE))
    llm = make_llm(llm_env, groq=client)
    with pytest.raises(LLMError) as info:
        ask(llm)
    assert not isinstance(info.value, QuotaExhausted) and not llm._exhausted


def test_roles_pick_their_own_route_and_fall_back_to_text(llm_env):
    light, heavy = FakeClient(lambda kw: GOOD), FakeClient(lambda kw: GOOD)
    from agent.llm import LLM
    llm = LLM(routes={"text": [("groq", "big")], "text_light": [("mistral", "small")], "vision": []},
              clients={"groq": heavy, "mistral": light}, cache_path=llm_env / "c.sqlite", usage_path=llm_env / "u.jsonl")
    llm.structured(purpose="t", system="s", user="light", schema=Answer, role="text_light")
    llm.structured(purpose="t", system="s", user="heavy", schema=Answer)
    assert (light.calls[0]["model"], heavy.calls[0]["model"]) == ("small", "big")
    no_light = LLM(routes={"text": [("groq", "big")], "vision": []}, clients={"groq": heavy},
                   cache_path=llm_env / "d.sqlite", usage_path=llm_env / "u.jsonl")
    assert no_light.structured(purpose="t", system="s", user="x", schema=Answer, role="text_light").model == "big"


def test_a_connection_error_after_retries_is_unreachable_and_the_next_provider_is_tried(llm_env):
    import httpx
    from agent.llm import Unreachable
    def down(kw):
        return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    only = make_llm(llm_env, groq=FakeClient(down))
    with pytest.raises(Unreachable, match="groq: unreachable"):
        ask(only)
    assert not only._unusable and not only._exhausted     # a network blip does not retire the provider
    backup = make_llm(llm_env, groq=FakeClient(down), mistral=FakeClient(lambda kw: GOOD))
    assert ask(backup).provider == "mistral"
