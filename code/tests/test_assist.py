import json
from agent.assist import break_tie, fill_unknown
from agent.media import MediaDescription, Scene
from agent.runner import plan_case
from agent.spec import parse_question
from conftest import make_llm
from fakes import FakeClient, scripted_handler


def spec_with_unknown(store, *fields):
    req = store.requests["case_43"]
    return req, parse_question(req).model_copy(update={"unknown_fields": list(fields)})


def test_spec_fallback_keeps_only_values_found_in_the_text(store, llm_env):
    req, spec = spec_with_unknown(store, "min_confirmed_outcomes", "followup_if_zero_ad", "required_creative")
    answer = {"min_confirmed_outcomes": 9, "followup_if_zero_ad": "ad_999", "required_creative": None}
    llm = make_llm(llm_env, mistral=FakeClient(lambda kw: json.dumps(answer)))
    filled = fill_unknown(llm, spec.model_copy(update={"min_confirmed_outcomes": None}), req, "limit text")
    assert filled.min_confirmed_outcomes == 9  # "at least 9 confirmed outcomes" is in the question
    assert filled.followup_if_zero_ad is None  # ad_999 is invented: rejected
    assert filled.unknown_fields == ["followup_if_zero_ad", "required_creative"]


def test_spec_fallback_values_may_come_from_the_limit_text(store, llm_env):
    req, spec = spec_with_unknown(store, "required_creative")
    llm = make_llm(llm_env, mistral=FakeClient(lambda kw: json.dumps({"required_creative": "caption-only"})))
    assert fill_unknown(llm, spec, req, "Inventory confirmed a caption-only placement.").required_creative == "caption-only"


def test_spec_fallback_is_not_called_without_a_fillable_unknown_field(store, llm_env):
    client = FakeClient(lambda kw: "{}")
    req, spec = spec_with_unknown(store, "shared_cap", "test")
    assert fill_unknown(make_llm(llm_env, mistral=client), spec, req, "") == spec
    assert client.calls == []


def tied_ads(store):
    return [store.ad["ad_97"], store.ad["ad_98"]]


def tie_llm(llm_env, ad_id, quote):
    """Each call gets its own cache file: the prompt is the same, the fake answer is not."""
    from agent.llm import LLM
    name = abs(hash((ad_id, quote)))
    client = FakeClient(lambda kw: json.dumps({"ad_id": ad_id, "quote": quote}))
    return LLM(routes={"text": [("mistral", "m")], "vision": []}, clients={"mistral": client}, cache_path=llm_env / f"tie{name}.sqlite",
               usage_path=llm_env / "usage.jsonl")


def test_tie_break_accepts_only_a_tied_ad_with_a_quote_from_that_ad(store, llm_env):
    ads = tied_ads(store)
    quote = ads[1].ad_copy.split(".")[0]
    assert break_tie(tie_llm(llm_env, "ad_98", quote), "req", ads, {}) == "ad_98"
    assert break_tie(tie_llm(llm_env, "ad_99", quote), "req", ads, {}) is None  # not one of the tied ads
    assert break_tie(tie_llm(llm_env, "ad_97", quote), "req", ads, {}) is None  # quote is from the other ad
    assert break_tie(tie_llm(llm_env, "ad_98", "invented words"), "req", ads, {}) is None


def test_tie_break_can_quote_the_media_description(store, llm_env):
    ads = tied_ads(store)
    described = {"ad_98": MediaDescription(summary="A phone on a table.", scenes=[Scene(at="00:00", what="A cup")],
                                           on_screen_text=["Order ahead"], objects=["phone"])}
    assert break_tie(tie_llm(llm_env, "ad_98", "order ahead"), "req", ads, described) == "ad_98"


def test_the_three_required_creative_ties_are_broken_by_the_llm(store, llm_env):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, mistral=client)
    for case_id in ("case_157", "case_257", "case_599"):
        req = store.requests[case_id]
        spec = parse_question(req)
        without = plan_case(store, req, spec)
        with_llm = plan_case(store, req, spec, llm)
        tied = with_llm.facts["creative_match"]["tied"]
        assert without.facts["creative_match"]["ad_id"] is None and len(tied) == 2
        picked = with_llm.facts["creative_match"]["ad_id"]
        assert picked in tied
        excluded = {c.ad_id for c in with_llm.candidates if (c.excluded_reason or "").startswith("does not use")}
        assert excluded == set(tied) - {picked}


def test_a_rejected_tie_break_gates_nothing(store, llm_env):
    llm = make_llm(llm_env, mistral=FakeClient(lambda kw: json.dumps({"ad_id": "ad_1", "quote": "nothing"})))
    req = store.requests["case_157"]
    plan = plan_case(store, req, parse_question(req), llm)
    assert plan.facts["creative_match"]["ad_id"] is None
    assert not any("required creative" in (c.excluded_reason or "") for c in plan.candidates)
