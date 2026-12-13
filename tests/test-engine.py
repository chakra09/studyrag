from studyrag.engine import REFUSAL_TEXT, Engine, check_citations
from studyrag.generation.prompts import NOT_FOUND
from studyrag.models import Usage


class FakeLLM:
    """Replays a canned answer so we can test what the engine does with it."""

    name = "fake/test"

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    @property
    def last_usage(self):
        return Usage(100, 20)

    def stream(self, messages):
        self.calls += 1
        for word in self.answer.split(" "):
            yield word + " "


def test_answer_has_citations(engine):
    out = engine.ask("What is Belady's anomaly?")
    assert not out["refused"]
    assert out["used_citations"]
    assert "[" in out["answer"]


def test_refuses_when_notes_dont_cover_it(engine):
    out = engine.ask("Explain TCP congestion control and slow start")
    assert out["refused"]
    assert out["answer"] == REFUSAL_TEXT


def test_weak_evidence_skips_the_llm(settings, samples):
    llm = FakeLLM("should never be called")
    e = Engine(settings, llm=llm)
    e.ingest_path(samples)
    out = e.ask("What is the capital of Australia?")
    assert out["refused"] and llm.calls == 0


def test_model_saying_not_found_becomes_a_refusal(settings, samples):
    e = Engine(settings, llm=FakeLLM(NOT_FOUND))
    e.ingest_path(samples)
    events = list(e.ask_stream("What is a deadlock?"))
    tokens = "".join(ev["text"] for ev in events if ev["type"] == "token")
    assert NOT_FOUND not in tokens  # the raw marker must never reach the user
    assert events[-1]["refused"]


def test_invented_citations_are_removed():
    text, used, _ = check_citations("Paging avoids external fragmentation [2][9].", n_sources=5)
    assert "[9]" not in text and used == [2]


def test_uncited_claims_lower_confidence(settings, samples):
    e = Engine(settings, llm=FakeLLM("Deadlock needs four conditions to hold at once and the OS ignores it mostly."))
    e.ingest_path(samples)
    out = e.ask("What are the conditions for deadlock?")
    assert out["confidence"] == "low"


def test_second_ask_is_cached(engine):
    first = engine.ask("What is thrashing?")
    second = engine.ask("what is thrashing")
    assert not first["cached"] and second["cached"]
    assert second["answer"] == first["answer"]


def test_cache_is_invalidated_by_new_documents(engine, samples, tmp_path):
    engine.ask("What is thrashing?")
    extra = tmp_path / "extra-notes.md"
    extra.write_text("# Extra\n\nThrashing can also be reduced by adding more RAM.\n")
    engine.ingest_path(extra)
    assert not engine.ask("What is thrashing?")["cached"]


def test_requests_are_logged(engine):
    engine.ask("What is a semaphore?")
    s = engine.store.summary()
    assert s["requests"] == 1 and s["latency_ms"]["p50"] is not None
