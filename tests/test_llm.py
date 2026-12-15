import json
from types import SimpleNamespace

from scamguard import llm


class FakeMessages:
    def __init__(self, text, stop="end_turn"):
        self.text, self.stop, self.kwargs = text, stop, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(stop_reason=self.stop, content=[SimpleNamespace(type="text", text=self.text)])


def fake_client(text, stop="end_turn"):
    msgs = FakeMessages(text, stop)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


def test_parses_structured_output():
    payload = {"verdict": "lua_dao", "scam_type": "otp", "reasons": ["Xin OTP"], "advice": "Không cung cấp OTP."}
    client, msgs = fake_client(json.dumps(payload, ensure_ascii=False))
    assert llm.explain("cho xin ma OTP", 0.9, ["asks_otp"], client=client) == payload
    # message text is passed as data inside tags, and the schema is enforced
    assert "<tin_nhan>" in msgs.kwargs["messages"][0]["content"]
    assert msgs.kwargs["output_config"]["format"]["schema"] == llm.SCHEMA


def test_refusal_returns_none():
    client, _ = fake_client("", stop="refusal")
    assert llm.explain("x", 0.5, [], client=client) is None


def test_bad_json_returns_none():
    client, _ = fake_client("not json")
    assert llm.explain("x", 0.5, [], client=client) is None
