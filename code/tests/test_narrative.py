import json

from agent.narrative import ComparisonText, CreativeText, Narrative, apply_narrative, validate_narrative, write_with_llm
from conftest import make_llm
from fakes import FakeClient, narrative_for, reply

PACK = {"case": {"case_id": "case_01", "budget_usd": 180.0, "as_of": "2026-06-05", "question": "Where should the next $180 go?"},
        "funded_usd": 165.0,
        "unallocated_usd": 15.0,
        "candidates": [{"ad": "ad_12", "scope": "scope_110", "funded_usd": 55.0, "primary": 9.0, "secondary_pct": 3.33}],
        "comparisons": [{"status": "analyzed", "comparison_id": "ab-test_01"}, {"status": "proposed"}],
        "creative": [{"source_id": "video-segment_02"}]}
COMPARISONS = [{"status": "analyzed", "finding": "old", "arms": ["arm_01"], "comparison_id": "ab-test_01"},
               {"status": "proposed", "arms": ["a", "b"], "varied": ["x"], "held_fixed": ["y"], "decision_rule": "old",
                "estimated_cost_usd": 50}]
CREATIVE = [{"ad_variant_id": "ad_13", "element": "opening shot", "proposed_change": "old", "reason": "old",
             "source_id": "video-segment_02"}]


FULL = {"comparisons": [ComparisonText(index=0, finding="Both arms are in the pack."),
                        ComparisonText(index=1, arms=["a", "b"], decision_rule="Switch if the result improves.")],
        "creative": [CreativeText(index=0, proposed_change="Change one thing.", reason="The pack supports it.")]}


def narrative(rationale="Fund ad_12 in scope_110 for $55. It costs $9 per order and 3.33% uninstall.", **kw):
    """A narrative that covers every comparison and creative entry unless a test overrides them."""
    return Narrative(rationale=rationale, **(FULL | kw))


def problems(n):
    return validate_narrative(n, PACK, COMPARISONS, CREATIVE)


def test_numbers_and_ids_from_the_pack_pass():
    assert problems(narrative()) == []
    assert problems(narrative("Spend $55.00 of $180. That is 3.3% and $9.0 per order. Pending since 2026-06-05.")) == []


def test_a_number_not_in_the_pack_is_rejected():
    assert any("$12" in p for p in problems(narrative("Fund ad_12 for $12.")))
    assert any("7.5%" in p for p in problems(narrative("Uninstalls are 7.5%.")))
    assert any("2.50" in p for p in problems(narrative("It costs 2.50 per order.")))


def test_small_counts_and_dates_are_not_checked():
    assert problems(narrative("It ran for 4 days and gave 12 orders from 25 installs on 2026-06-08.")) == []


def test_an_id_not_in_the_pack_is_rejected():
    assert any("ad_99" in p for p in problems(narrative("Fund ad_99 instead.")))
    assert any("scope_7" in p for p in problems(narrative("Scope scope_7 is closed.")))
    assert any("ab-test_9" in p for p in problems(narrative("See ab-test_9.")))


def test_every_comparison_and_creative_entry_needs_text():
    missing = narrative(comparisons=[ComparisonText(index=0, finding="Only the first.")], creative=[])
    found = problems(missing)
    assert "comparison 1 has no text" in found and "creative 0 has no text" in found
    assert problems(narrative()) == []


def test_the_sentence_limit_and_indexes_are_checked():
    assert any("sentences" in p for p in problems(narrative("A. B. C. D. E. F. G.")))
    assert any("index 5" in p for p in problems(narrative(comparisons=[ComparisonText(index=5, finding="x")])))
    assert any("index 3" in p for p in problems(narrative(creative=[CreativeText(index=3, proposed_change="a", reason="b")])))
    assert any("needs a finding" in p for p in problems(narrative(comparisons=[ComparisonText(index=0)])))
    assert any("two arms" in p for p in problems(narrative(comparisons=[ComparisonText(index=1, arms=["only one"])])))


def test_text_in_comparison_and_creative_fields_is_checked_too():
    bad = narrative(comparisons=[ComparisonText(index=0, finding="Cost fell to $3.21."),
                                 ComparisonText(index=1, arms=["a", "b"], decision_rule="Switch if better.")],
                    creative=[CreativeText(index=0, proposed_change="Use 40% off.", reason="ok")])
    assert len(problems(bad)) == 2


def test_apply_changes_text_only():
    n = narrative("Fund ad_12.", comparisons=[
        ComparisonText(index=0, finding="New finding."),
        ComparisonText(index=1, arms=["Now", "Then"], varied=["wording"], held_fixed=["audience"], decision_rule="New rule.")],
        creative=[CreativeText(index=0, proposed_change="New change.", reason="New reason.")])
    comps, creative = apply_narrative(n, COMPARISONS, CREATIVE)
    assert comps[0]["finding"] == "New finding." and comps[0]["arms"] == ["arm_01"]  # arm ids of an analyzed entry stay
    assert comps[0]["comparison_id"] == "ab-test_01"
    assert (comps[1]["arms"], comps[1]["decision_rule"], comps[1]["estimated_cost_usd"]) == (["Now", "Then"], "New rule.", 50)
    assert creative[0]["proposed_change"] == "New change." and creative[0]["source_id"] == "video-segment_02"
    assert creative[0]["ad_variant_id"] == "ad_13" and COMPARISONS[0]["finding"] == "old"  # inputs untouched


def test_a_rejected_text_is_retried_once_with_the_problems_then_accepted(llm_env):
    good = json.dumps(narrative_for(PACK))
    bad = json.dumps({"rationale": "Fund ad_99 for $12."})
    replies = iter([bad, good])
    client = FakeClient(lambda kw: next(replies))
    result, problems_ = write_with_llm(make_llm(llm_env, mistral=client), PACK, COMPARISONS, CREATIVE)
    assert result is not None and problems_ == []
    assert "rejected" in client.calls[1]["messages"][1]["content"] and "ad_99" in client.calls[1]["messages"][1]["content"]


def test_two_rejections_give_none_so_the_template_is_used(llm_env):
    client = FakeClient(lambda kw: json.dumps({"rationale": "Fund ad_99 for $12."}))
    result, problems_ = write_with_llm(make_llm(llm_env, mistral=client), PACK, COMPARISONS, CREATIVE)
    assert result is None and any("ad_99" in p for p in problems_) and len(client.calls) == 2


def test_an_llm_error_gives_none(llm_env):
    client = FakeClient(lambda kw: reply("", finish="stop"))
    assert write_with_llm(make_llm(llm_env, mistral=client), PACK, COMPARISONS, CREATIVE)[0] is None


def test_a_yes_no_question_needs_a_rationale_that_starts_with_yes_or_no():
    pack = {**PACK, "case": {**PACK["case"], "question": "Can we commit the last $160 today? The client needs orders."}}
    def check(text):
        return validate_narrative(narrative(text), pack, COMPARISONS, CREATIVE)
    assert any("yes/no question" in p for p in check("Fund ad_12 in scope_110 for $55."))
    assert check("Yes. Fund ad_12 in scope_110 for $55.") == [] and check("No, only $55 is supportable.") == []
    open_question = {**PACK, "case": {**PACK["case"], "question": "Where should the next $160 go? Can we split it?"}}
    assert validate_narrative(narrative("Fund ad_12 in scope_110 for $55."), open_question, COMPARISONS, CREATIVE) == []


def test_a_text_may_not_credit_an_element_when_no_comparison_in_the_pack_does():
    pack = PACK | {"comparisons": [{"status": "analyzed", "comparison_id": "ab-test_01", "credit": None}, {"status": "proposed"}]}
    bad = narrative("We can claim it because the account team credits a single creative edit.")
    assert any("credit" in p for p in validate_narrative(bad, pack, COMPARISONS, CREATIVE))
    for fine in ("No single creative element can be credited, so an isolating test is needed.",
                 "The credit is not isolated, so we cannot attribute it to one edit."):
        assert validate_narrative(narrative(fine), pack, COMPARISONS, CREATIVE) == []
    credited = PACK | {"comparisons": [{"status": "analyzed", "credit": "the opening line"}, {"status": "proposed"}]}
    assert validate_narrative(bad, credited, COMPARISONS, CREATIVE) == []   # a comparison does credit an element
