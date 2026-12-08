"""Agent loop with a scripted fake client (no API call)."""
from types import SimpleNamespace as NS

import pytest

from devils_advocate import agent, rag


def usage(i=100, o=50):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=0, cache_creation_input_tokens=0,
              output_tokens_details=None)


def tool_turn(*calls):
    return NS(stop_reason="tool_use", usage=usage(),
              content=[NS(type="tool_use", id=f"t{i}", name=n, input=inp) for i, (n, inp) in enumerate(calls)])


def text_turn(text):
    return NS(stop_reason="end_turn", usage=usage(), content=[NS(type="text", text=text)])


class FakeClient:
    def __init__(self, script):
        self.script, self.seen = list(script), []
        self.messages = NS(create=self.create)

    def create(self, **kw):
        self.seen.append(kw)
        return self.script.pop(0)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "LOG_FILE", tmp_path / "run.jsonl")
    monkeypatch.setattr(rag, "get_by_id", lambda i: {"id": i, "code": "Test Act", "number": "1", "title": "T",
                        "text": "x" * 7000, "extent": "E+W", "url": "u"} if i == "ok" else None)
    monkeypatch.setattr(rag, "search", lambda q, k=5: [{"id": "ok", "code": "Test Act", "number": "1",
                        "title": "T", "extent": "", "preview": "p"}])

    def install(script):
        c = FakeClient(script)
        monkeypatch.setattr(agent, "_client", c)
        return c
    return install


def test_loop_reads_sources_and_returns_text(fake):
    c = fake([tool_turn(("search_law", {"query": "q"})),
              tool_turn(("read_statute", {"id": "ok"}), ("read_statute", {"id": "bad"})),
              text_turn("plea")])
    text, sources, info = agent.run("thesis", "long")
    assert text == "plea" and sources == ["ok"] and info["rounds"] == 2 and not info["forced"]
    # exactly one cache breakpoint among messages + one on the system prompt
    last = c.seen[-1]
    marks = [b for m in last["messages"] if isinstance(m["content"], list)
             for b in m["content"] if isinstance(b, dict) and "cache_control" in b]
    assert len(marks) == 1 and last["system"][0]["cache_control"]
    errors = [b["is_error"] for b in last["messages"][-2]["content"] if b["type"] == "tool_result"]
    assert errors == [False, True]


def test_round_limit_closes_research(fake):
    c = fake([tool_turn(("search_law", {"query": "q"})), text_turn("final")])
    text, _, info = agent.run("thesis", "short", rounds=1)
    assert text == "final" and info["forced"] and "round limit" in info["reason"]
    assert c.seen[-1]["tool_choice"] == {"type": "none"}


def test_read_statute_pages_long_text(fake):
    out = agent.read_statute("ok")
    assert "offset=6000" in out
    assert "more characters" not in agent.read_statute("ok", offset=6000)
