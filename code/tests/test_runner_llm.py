import json

import pytest

import main
from agent import config, runner
from agent.runner import run_case, run_cases
from conftest import make_llm
from fakes import FakeClient, schema_name, scripted_handler

PILOT = ["case_01", "case_34", "case_36", "case_43", "case_46", "case_52", "case_54", "case_55", "case_59", "case_61",
         "case_62", "case_68", "case_75", "case_82", "case_91", "case_126", "case_157", "case_293", "case_433", "case_636"]
NUMBERS_AND_PLAN = ("allocations_json", "unallocated_budget_usd", "decision_metrics_json")


@pytest.fixture
def traces(tmp_path):
    return tmp_path / "traces"


def trace_of(traces, case_id):
    return json.loads((traces / f"{case_id}.json").read_text(encoding="utf-8"))


def test_the_llm_writes_text_only_allocations_and_metrics_are_identical(store, llm_env, traces):
    llm = make_llm(llm_env, mistral=FakeClient(scripted_handler()))
    for case_id in ("case_01", "case_36", "case_52", "case_126", "case_293"):
        plain, written = run_case(store, case_id, traces, None), run_case(store, case_id, traces, llm)
        assert all(plain[k] == written[k] for k in NUMBERS_AND_PLAN), case_id
        assert plain["rationale"] != written["rationale"] and "The plan funds $" in written["rationale"]
        assert trace_of(traces, case_id)["narrative"]["source"] == "llm"
        assert trace_of(traces, case_id)["narrative"]["rejected"] == []


def test_text_fields_change_but_ids_statuses_and_costs_do_not(store, llm_env, traces):
    llm = make_llm(llm_env, mistral=FakeClient(scripted_handler()))
    plain, written = run_case(store, "case_636", traces, None), run_case(store, "case_636", traces, llm)
    before, after = json.loads(plain["comparisons_json"])[0], json.loads(written["comparisons_json"])[0]
    assert before["arms"] != after["arms"]
    for key in ("status", "comparison_id", "estimated_cost_usd", "available_for_test_usd", "fits_budget"):
        assert before[key] == after[key]
    cb, ca = json.loads(plain["creative_recommendations_json"])[0], json.loads(written["creative_recommendations_json"])[0]
    assert (cb["ad_variant_id"], cb["source_id"], cb["reference"]) == (ca["ad_variant_id"], ca["source_id"], ca["reference"])
    assert plain["evidence_refs_json"] == written["evidence_refs_json"]


def test_a_rejected_narrative_falls_back_to_the_template(store, llm_env, traces):
    def handler(kw):
        return json.dumps({"rationale": "Fund ad_99 for $12."}) if schema_name(kw) == "Narrative" else scripted_handler()(kw)
    llm = make_llm(llm_env, mistral=FakeClient(handler))
    template = run_case(store, "case_01", traces, None)["rationale"]
    row = run_case(store, "case_01", traces, llm)
    assert row["rationale"] == template
    narrative = trace_of(traces, "case_01")["narrative"]
    assert narrative["source"] == "template" and any("ad_99" in p for p in narrative["rejected"])


def test_the_pilot_cases_pass_the_validator_on_a_worker_pool_and_a_warm_rerun_makes_no_calls(store, llm_env, traces):
    seen = []
    client = FakeClient(scripted_handler(seen))
    llm = make_llm(llm_env, mistral=client)
    rows = run_cases(store, PILOT, llm, workers=2, trace_dir=traces)
    assert [r["case_id"] for r in rows] == PILOT
    sources = [trace_of(traces, c)["narrative"]["source"] for c in PILOT]
    assert sources.count("llm") == len(PILOT)
    first_calls = len(client.calls)
    assert seen.count("Narrative") == len(PILOT) and first_calls == len(seen)

    warm = make_llm(llm_env, mistral=client)  # a new process: only the cache and the checkpoints remain
    again = run_cases(store, PILOT, warm, workers=2, trace_dir=traces)
    assert again == rows and len(client.calls) == first_calls
    assert {trace_of(traces, c)["narrative"]["source"] for c in PILOT} == {"checkpoint"}


def test_an_interrupted_run_resumes_without_redoing_finished_cases(store, llm_env, traces):
    seen = []
    client = FakeClient(scripted_handler(seen))
    run_cases(store, PILOT[:5], make_llm(llm_env, mistral=client), workers=2, trace_dir=traces)
    done = seen.count("Narrative")
    run_cases(store, PILOT, make_llm(llm_env, mistral=client), workers=2, trace_dir=traces)
    assert seen.count("Narrative") == len(PILOT) and done == 5


def test_a_changed_prompt_invalidates_the_checkpoints(store, llm_env, traces, monkeypatch):
    seen = []
    client = FakeClient(scripted_handler(seen))
    run_case(store, "case_01", traces, make_llm(llm_env, mistral=client))
    monkeypatch.setattr(runner, "SYSTEM", "a different system prompt")
    run_case(store, "case_01", traces, make_llm(llm_env, mistral=client))
    assert trace_of(traces, "case_01")["narrative"]["source"] == "llm"  # recomputed, not taken from the checkpoint
    assert seen.count("Narrative") == 1  # the checkpoint is ignored, the unchanged prompt is still answered by the cache


def test_llm_calls_are_traced_without_secrets(store, llm_env, traces):
    run_case(store, "case_34", traces, make_llm(llm_env, mistral=FakeClient(scripted_handler())))
    text = (traces / "case_34.json").read_text(encoding="utf-8")
    calls = json.loads(text)["llm_calls"]
    assert {c["purpose"] for c in calls} >= {"media", "narrative"} and "test-key" not in text
    assert all(set(c) == {"purpose", "provider", "model", "input_tokens", "output_tokens", "cache_hit", "seconds",
                          "rate_limit"} for c in calls)


def test_media_is_described_only_for_cases_that_need_it_and_the_cap_holds(store, llm_env, traces):
    seen = []
    llm = make_llm(llm_env, mistral=FakeClient(scripted_handler(seen)))
    run_case(store, "case_43", traces, llm)  # a plain allocation: no creative question
    assert "MediaDescription" not in seen
    run_case(store, "case_126", traces, llm)  # same-master comparison: the shared master is described once
    assert seen.count("MediaDescription") == 1


def test_no_llm_makes_no_client_and_no_network(store, monkeypatch, traces):
    monkeypatch.setattr(main, "LLM", lambda: pytest.fail("the LLM must not be built with --no-llm"))
    monkeypatch.setattr("sys.argv", ["main.py", "--no-llm", "--cases", "case_01"])
    monkeypatch.setattr(config, "DEBUG_OUTPUT_CSV", traces.parent / "out.csv")
    main.main()
    assert (traces.parent / "out.csv").exists()


def test_main_explains_a_missing_key(monkeypatch):
    for name in ("MINISTRAL_LLM_API_KEY", "GROQ_LLM_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr("sys.argv", ["main.py", "--cases", "case_01"])
    with pytest.raises(SystemExit, match="no API key"):
        main.main()
    monkeypatch.setattr("sys.argv", ["main.py", "--list-models"])
    with pytest.raises(SystemExit, match="no API key"):
        main.main()


def narrative_prompts(client):
    return [json.loads(c["messages"][1]["content"].split("\n\nYour previous")[0]) for c in client.calls
            if schema_name(c) == "Narrative"]


def test_clearance_recommendations_cite_the_limit_id_and_the_exact_requirement(store, llm_env, traces):
    row = run_case(store, "case_52", traces, None)
    recs = [r for r in json.loads(row["creative_recommendations_json"]) if r["element"] == "creative requirement"]
    note = trace_of(traces, "case_52")["facts"]["clearance"][0]
    assert "top 76% of its height" in note["requirement"]
    assert recs[0]["source_id"] == note["limit_id"] and recs[0]["reference"] == note["requirement"]
    assert recs[0]["ad_variant_id"] == note["ad_id"]
    assert note["limit_id"] in {e["source_id"] for e in json.loads(row["evidence_refs_json"])}


def test_the_fact_pack_carries_clearance_media_credit_and_the_peer_creative(store, llm_env, traces):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, mistral=client)
    run_case(store, "case_52", traces, llm)
    run_case(store, "case_126", traces, llm)
    run_case(store, "case_68", traces, llm)
    clearance, same_master, peer = narrative_prompts(client)
    assert "top 76% of its height" in clearance["clearance"][0]["requirement"] and clearance["media"]
    credited = same_master["comparisons"][0]
    assert credited["isolated"] and credited["credit"].startswith("served video window") and same_master["media"]
    assert peer["peer_ads"][0]["ad"] == "ad_95" and "ad_95" in peer["media"]  # the idea comes from the described peer creative
    assert peer["answers"]["benchmark"]["usable"] is False  # its numbers are not a benchmark: only the creative is used


def test_the_fact_pack_holds_every_number_the_text_may_use(store, llm_env, traces):
    client = FakeClient(scripted_handler())
    run_case(store, "case_636", traces, make_llm(llm_env, mistral=client))
    (pack,) = narrative_prompts(client)
    assert pack["funded_usd"] == 90 and pack["unallocated_usd"] == 60
    assert pack["comparisons"][0]["estimated_cost_usd"] == 50 and pack["comparisons"][0]["fits_budget"] is True
    funded = [c for c in pack["candidates"] if "funded_usd" in c]
    assert [(c["ad"], c["funded_usd"], c["limited_by"]) for c in funded] == [("ad_139", 90.0, "ad_limit")]
    assert all(k not in pack for k in ("brief", "evidence_ids", "allocations"))  # fields the narrative never used


def test_a_provider_with_no_billing_makes_every_case_fall_back_to_the_template(store, llm_env, traces):
    import openai
    from fakes import api_error
    client = FakeClient(lambda kw: api_error(openai.APIStatusError, 402))
    llm = make_llm(llm_env, mistral=client)
    rows = run_cases(store, PILOT[:3], llm, workers=1, trace_dir=traces)
    plain = run_cases(store, PILOT[:3], None, trace_dir=traces)
    assert rows == plain and len(client.calls) == 1  # one rejected call, then the provider is skipped
    assert trace_of(traces, "case_01")["narrative"]["source"] == "template"


def test_list_models_reports_a_rejected_key_per_provider(monkeypatch, capsys, llm_env):
    import openai
    from fakes import api_error
    monkeypatch.setattr(main, "list_models", lambda name: (_ for _ in ()).throw(api_error(openai.BadRequestError, 400))
                        if name == "groq" else ["model-a", "model-b"])
    main.print_models()
    out = capsys.readouterr().out
    assert "mistral: model-a, model-b" in out and "groq: the provider rejected the request (HTTP 400)" in out
    assert "test-key" not in out


def test_without_a_vision_provider_media_is_skipped_with_a_trace_note_and_the_case_still_gets_text(store, llm_env, traces):
    from agent.llm import LLM
    client = FakeClient(scripted_handler())
    text_only = LLM(routes={"text": [("groq", "m")], "vision": []}, clients={"groq": client},
                    cache_path=llm_env / "t.sqlite", usage_path=llm_env / "u.jsonl")
    row = run_case(store, "case_126", traces, text_only)
    note = trace_of(traces, "case_126")["narrative"]
    assert note["source"] == "llm" and note["media_skipped"]
    assert "MediaDescription" not in [schema_name(c) for c in client.calls]
    narrative_pack = narrative_prompts(client)[0]
    assert "media" not in narrative_pack and row["rationale"]  # an empty section is left out of the pack


def test_a_vision_provider_that_is_dead_does_not_stop_the_run(store, llm_env, traces):
    import openai
    from fakes import api_error
    from agent.llm import LLM
    text = FakeClient(scripted_handler())
    vision = FakeClient(lambda kw: api_error(openai.APIStatusError, 402))
    llm = LLM(routes={"text": [("groq", "t")], "vision": [("mistral", "v")]}, clients={"groq": text, "mistral": vision},
              cache_path=llm_env / "t.sqlite", usage_path=llm_env / "u.jsonl")
    run_case(store, "case_126", traces, llm)
    note = trace_of(traces, "case_126")["narrative"]
    assert note["source"] == "llm" and note["media_skipped"] and len(vision.calls) == 1


def test_the_usage_printout_names_rate_limited_calls(llm_env, capsys):
    import openai
    from fakes import api_error
    llm = make_llm(llm_env, groq=FakeClient(lambda kw: api_error(openai.RateLimitError, 429)),
                   mistral=FakeClient(lambda kw: json.dumps({"text": "hi"})))
    from pydantic import BaseModel

    class Answer(BaseModel):
        text: str
    llm.structured(purpose="t", system="s", user="u", schema=Answer)
    main.print_usage(llm, 2.0, 1)
    out = capsys.readouterr().out
    assert "groq: 1 calls still rate limited (429)" in out and "mistral/text-mistral: 1 calls" in out


def test_a_peer_idea_question_gets_a_creative_entry_citing_the_peer_ad(store, llm_env, traces):
    row = run_case(store, "case_68", traces, None)
    (rec,) = json.loads(row["creative_recommendations_json"])
    assert rec["ad_variant_id"] is None and rec["element"] == "peer creative idea" and rec["source_id"] == "ad_95"
    assert rec["reference"] in " ".join((store.ad["ad_95"].ad_copy or "").split())  # a real line of the peer's copy
    assert "benchmark" in rec["reason"]


def test_the_follow_up_test_is_about_the_funded_ad_when_it_has_video_data(store, llm_env, traces):
    run_case(store, "case_126", traces, None)
    proposal = trace_of(traces, "case_126")["facts"]["proposal"]
    assert proposal["ad_id"] == "ad_199" and proposal["segment"]["ad_id"] == "ad_199"  # not the unfunded ad_198
    run_case(store, "case_34", traces, None)  # nothing funded: the best moment of any video in the case
    assert trace_of(traces, "case_34")["facts"]["proposal"]["segment"]["segment_report_id"] == "video-segment_473"


def test_the_prompt_version_was_bumped_with_the_prompt(llm_env):
    from agent.llm import PROMPT_VERSION
    from agent.narrative import SYSTEM
    assert PROMPT_VERSION == "3" and "exactly one item per pack comparison" in SYSTEM and 'starts with "Yes" or "No"' in SYSTEM


def test_a_daily_quota_leaves_cases_pending_and_nothing_is_written(store, llm_env, traces, monkeypatch, capsys):
    import openai
    from fakes import api_error
    from agent import config
    daily = "Error code: 429 - Rate limit reached on tokens per day (TPD): Limit 200000, Used 199999"
    client = FakeClient(lambda kw: api_error(openai.RateLimitError, 429, daily))
    llm = make_llm(llm_env, groq=client)
    rows = run_cases(store, PILOT[:3], llm, workers=1, trace_dir=traces)
    assert rows == [None, None, None]                       # pending, not template
    assert trace_of(traces, "case_01")["narrative"]["source"] == "pending"
    assert not (config.CACHE_DIR / "rows" / "case_01.json").exists()
    out = traces.parent / "rows.csv"
    monkeypatch.setattr(main, "LLM", lambda: llm)
    monkeypatch.setattr("sys.argv", ["main.py", "--cases", "case_01,case_34", "--out", str(out), "--traces", str(traces)])
    with pytest.raises(SystemExit, match="2 of 2 cases are pending"):
        main.main()
    assert not out.exists()


def test_a_pending_case_is_picked_up_by_the_next_run_and_finished_cases_are_kept(store, llm_env, traces):
    import openai
    from fakes import api_error
    state = {"daily": False}
    scripted = scripted_handler()
    def handler(kw):
        if state["daily"] and schema_name(kw) == "Narrative":
            return api_error(openai.RateLimitError, 429, "Error code: 429 - on tokens per day (TPD): Limit 1")
        return scripted(kw)
    client = FakeClient(handler)
    first = run_cases(store, PILOT[:2], make_llm(llm_env, groq=client), workers=1, trace_dir=traces)
    state["daily"] = True
    mixed = run_cases(store, PILOT[:4], make_llm(llm_env, groq=client), workers=1, trace_dir=traces)
    assert mixed[:2] == first and mixed[2:] == [None, None]   # finished rows come from checkpoints, the rest wait
    state["daily"] = False
    done = run_cases(store, PILOT[:4], make_llm(llm_env, groq=client), workers=1, trace_dir=traces)
    assert all(done) and done[:2] == first


def test_template_for_a_family_skips_the_llm_for_it(store, llm_env, traces):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, groq=client)
    row = run_cases(store, ["case_43", "case_52"], llm, workers=1, trace_dir=traces, template_families=frozenset({"ALLOCATE"}))
    assert trace_of(traces, "case_43")["narrative"]["source"] == "template: chosen family"   # ALLOCATE: template
    assert trace_of(traces, "case_52")["narrative"]["source"] == "llm"        # TEST_PRICED / CREDIT_EDIT: LLM
    assert row[0]["rationale"] == run_case(store, "case_43", traces, None)["rationale"]


def test_the_light_families_use_the_light_role(store, llm_env, traces):
    from agent.llm import LLM
    light, heavy = FakeClient(scripted_handler()), FakeClient(scripted_handler())
    llm = LLM(routes={"text": [("groq", "big")], "text_light": [("mistral", "small")], "vision": []},
              clients={"groq": heavy, "mistral": light}, cache_path=llm_env / "r.sqlite", usage_path=llm_env / "u.jsonl")
    run_case(store, "case_43", traces, llm)    # ALLOCATE
    run_case(store, "case_52", traces, llm)    # not a light family
    assert [c["model"] for c in light.calls] == ["small"] and {c["model"] for c in heavy.calls} == {"big"}


def test_a_network_failure_leaves_the_case_pending_instead_of_crashing_the_run(store, llm_env, traces):
    import httpx
    import openai
    down = FakeClient(lambda kw: openai.APIConnectionError(request=httpx.Request("POST", "http://x")))
    llm = make_llm(llm_env, groq=down)
    assert run_cases(store, PILOT[:2], llm, workers=1, trace_dir=traces) == [None, None]
    pending = trace_of(traces, "case_01")["narrative"]
    assert pending["source"] == "pending" and "unreachable" in pending["rejected"][0]
    up = FakeClient(scripted_handler())
    rows = run_cases(store, PILOT[:2], make_llm(llm_env, groq=up), workers=1, trace_dir=traces)  # the network is back
    assert all(rows) and trace_of(traces, "case_01")["narrative"]["source"] == "llm"


def test_a_light_family_case_with_comparison_text_still_goes_to_the_strong_model(store, llm_env, traces):
    from agent.llm import LLM
    light, heavy = FakeClient(scripted_handler()), FakeClient(scripted_handler())
    llm = LLM(routes={"text": [("groq", "big")], "text_light": [("mistral", "small")], "vision": []},
              clients={"groq": heavy, "mistral": light}, cache_path=llm_env / "r2.sqlite", usage_path=llm_env / "u.jsonl")
    run_case(store, "case_01", traces, llm)   # family ALLOCATE, but it has an analyzed comparison and a proposed test
    assert light.calls == [] and {c["model"] for c in heavy.calls} == {"big"}


def test_the_fact_pack_numbers_its_entries_and_flags_a_yes_no_question(store, llm_env, traces):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, groq=client)
    run_case(store, "case_01", traces, llm)
    run_case(store, "case_43", traces, llm)
    one, forty_three = narrative_prompts(client)
    assert [c["index"] for c in one["comparisons"]] == [0, 1] and [c["index"] for c in one["creative"]] == [0]
    assert "answer_starts_with" not in one["case"] and forty_three["case"]["answer_starts_with"] == "Yes or No"
    assert forty_three["comparisons"] == [] and forty_three["creative"] == []   # empty lists are stated, never omitted


def test_net_value_candidates_state_the_unit_value_and_the_contribution(store, llm_env, traces):
    client = FakeClient(scripted_handler())
    run_case(store, "case_36", traces, make_llm(llm_env, groq=client))
    (pack,) = narrative_prompts(client)
    by_ad = {c["ad"]: c for c in pack["candidates"]}
    assert (by_ad["ad_09"]["unit_value"], by_ad["ad_09"]["contribution"]) == (22.0, 6160.0)   # 280 x $22
    assert (by_ad["ad_11"]["unit_value"], by_ad["ad_11"]["contribution"]) == (25.0, 5600.0)   # 224 x $25


def test_only_plain_allocations_go_to_the_light_model(store, llm_env, traces):
    from agent.llm import LLM
    light, heavy = FakeClient(scripted_handler()), FakeClient(scripted_handler())
    llm = LLM(routes={"text": [("groq", "big")], "text_light": [("mistral", "small")], "vision": []},
              clients={"groq": heavy, "mistral": light}, cache_path=llm_env / "r3.sqlite", usage_path=llm_env / "u.jsonl")
    for case_id in ("case_43", "case_62", "case_82", "case_293"):
        run_case(store, case_id, traces, llm)
    assert len(light.calls) == 2   # case_43 and case_62
    assert len(heavy.calls) == 2   # case_82 (shared cap, asks for a test) and case_293 (booking options)


def test_the_fact_pack_states_the_rules_that_change_the_plan(store, llm_env, traces):
    client = FakeClient(scripted_handler())
    llm = make_llm(llm_env, groq=client)
    run_case(store, "case_82", traces, llm)
    run_case(store, "case_43", traces, llm)
    run_case(store, "case_54", traces, llm)
    shared, threshold, block = narrative_prompts(client)
    assert shared["rules"]["shared_cap"] == {"ad_ids": ["ad_135", "ad_136"], "amount_usd": 110.0}
    assert threshold["rules"] == {"min_confirmed_outcomes": 9} and block["rules"]["allocation_mode"] == "single_block"


def test_a_change_to_the_fact_pack_builder_or_the_routing_invalidates_checkpoints(store, llm_env, traces, monkeypatch):
    seen = []
    client = FakeClient(scripted_handler(seen))
    llm = make_llm(llm_env, groq=client)
    run_case(store, "case_43", traces, llm)
    assert trace_of(traces, "case_43")["narrative"]["source"] == "llm"
    run_case(store, "case_43", traces, llm)
    assert trace_of(traces, "case_43")["narrative"]["source"] == "checkpoint"
    monkeypatch.setattr(config, "FAMILY_ROLE", {"ALLOCATE": "text"})                   # the routing changed
    run_case(store, "case_43", traces, llm)
    assert trace_of(traces, "case_43")["narrative"]["source"] == "llm"


def test_finalize_gives_the_template_to_every_case_without_a_checkpoint_and_writes_the_csv(store, llm_env, traces, monkeypatch):
    import openai
    from fakes import api_error
    state = {"daily": False}
    scripted = scripted_handler()
    def handler(kw):
        if state["daily"]:
            return api_error(openai.RateLimitError, 429, "Error code: 429 - on tokens per day (TPD): Limit 1")
        return scripted(kw)
    client = FakeClient(handler)
    first = run_cases(store, PILOT[:2], make_llm(llm_env, groq=client), workers=1, trace_dir=traces)
    state["daily"] = True
    llm = make_llm(llm_env, groq=client)
    rows = run_cases(store, PILOT[:4], llm, workers=1, trace_dir=traces, finalize=True)
    assert rows[:2] == first and all(rows)                       # nothing is left pending
    assert [trace_of(traces, c)["narrative"]["source"] for c in PILOT[:4]] == ["checkpoint", "checkpoint", "template: quota/deadline", "template: quota/deadline"]
    assert rows[2]["rationale"] == run_case(store, PILOT[2], traces, None)["rationale"]
    out = traces.parent / "final.csv"
    monkeypatch.setattr(main, "LLM", lambda: llm)
    monkeypatch.setattr("sys.argv", ["main.py", "--cases", ",".join(PILOT[:4]), "--finalize", "--out", str(out), "--traces", str(traces)])
    main.main()
    assert out.exists()


def test_the_template_answers_the_question_first_and_states_the_rules(store, traces):
    commit = run_case(store, "case_102", traces, None)["rationale"]            # "Can we commit the last $130 today?"
    assert commit.startswith("Yes, $130 can be committed:") and "at least 11 confirmed outcomes" in commit
    affect = run_case(store, "case_100", traces, None)["rationale"]            # "should the comparison affect today's spend?"
    assert affect.startswith("No, the comparison should not change today's spend: the proposed test is only a proposal and is awaiting approval")
    assert "Recommended comparison:" in affect and affect.count(".") <= 8
    credit = run_case(store, "case_134", traces, None)["rationale"]            # "What can we claim?" with two changed elements
    assert credit.startswith("No, no single creative element can be credited:") and "Comparison ab-test_134" in credit
    deck = run_case(store, "case_353", traces, None)["rationale"]
    assert "By the deck's claimed metric" in deck and "stays unallocated because" in deck
