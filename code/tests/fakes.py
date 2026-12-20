"""Stand-ins for the OpenAI client. Tests never touch the network."""
import json
import re
from types import SimpleNamespace

import httpx


def reply(content, finish="stop", refusal=None, tokens=(10, 5)):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=tokens[0], completion_tokens=tokens[1]))


def api_error(cls, status, message="boom"):
    return cls(message, response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


class FakeClient:
    """handler(kwargs) returns the reply text, a ready reply object, or an exception to raise."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []
        self.headers = {"x-ratelimit-remaining-tokens": "5000", "x-ratelimit-limit-tokens": "8000"}
        self.chat = SimpleNamespace(completions=SimpleNamespace(
            with_raw_response=SimpleNamespace(create=self._create)))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.handler(kwargs)
        if isinstance(out, Exception):
            raise out
        completion = out if hasattr(out, "choices") else reply(out)
        return SimpleNamespace(headers={**self.headers, "content-type": "application/json"}, parse=lambda: completion)


def schema_name(kwargs):
    fmt = kwargs["response_format"]
    return fmt["json_schema"]["name"] if fmt["type"] == "json_schema" else None


def user_text(kwargs):
    content = kwargs["messages"][1]["content"]
    return content if isinstance(content, str) else content[0]["text"]


def narrative_for(pack):
    """A valid narrative that only uses numbers and ids from the pack."""
    comparisons = [
        {"index": i, "finding": "The arms are reported as in the pack."} if c["status"] == "analyzed" else
        {"index": i, "arms": ["Current ad", "Revised ad"], "varied": [c.get("varied", ["element"])[0]],
         "held_fixed": ["audience", "placement"],
         "decision_rule": "Switch if the primary metric improves and the secondary stays within its limit."}
        for i, c in enumerate(pack.get("comparisons", []))]
    creative = [{"index": i, "proposed_change": "Change only the stated element.",
                 "reason": "The evidence in the pack supports a test."} for i in range(len(pack.get("creative", [])))]
    first = re.split(r"(?<=[.?!])\s+", pack["case"]["question"].strip())[0]
    opener = "Yes. " if re.match(r"(?:Can|Could|Should|Is|Are|Does|Do|Will|Would)\b", first) and first.endswith("?") else ""
    return {"rationale": f"{opener}The plan funds ${pack['funded_usd']:g} of the ${pack['case']['budget_usd']:g} budget. "
                         f"${pack['unallocated_usd']:g} stays unallocated.",
            "comparisons": comparisons, "creative": creative}


def scripted_handler(counter=None):
    """Answers every purpose the pipeline asks for, from the prompt itself."""
    def handler(kwargs):
        if counter is not None:
            counter.append(schema_name(kwargs))
        name = schema_name(kwargs)
        if name == "Narrative":
            return json.dumps(narrative_for(json.loads(user_text(kwargs).split("\n\nYour previous")[0])))
        if name == "MediaDescription":
            return json.dumps({"summary": "A product shot.", "scenes": [{"at": "00:00", "what": "A phone."}],
                               "on_screen_text": ["Order ahead"], "objects": ["phone"]})
        if name == "TieChoice":
            ad = json.loads(user_text(kwargs))["ads"][0]
            return json.dumps({"ad_id": ad["ad_id"], "quote": (ad["copy"] or "").split(".")[0]})
        return json.dumps({})
    return handler
