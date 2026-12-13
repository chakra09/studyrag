from studyrag.models import Chunk
from studyrag.retrieval.index import Index, SearchConfig, rrf_fuse
from studyrag.retrieval.lexical import tokenize


def _chunk(i, text, doc_type="notes"):
    return Chunk(id=str(i), source="x.pdf", doc_type=doc_type, page_start=1, page_end=1, section="", text=text)


def test_rrf_rewards_agreement():
    chunks = [_chunk(i, f"c{i}") for i in range(4)]
    # chunk 2 is 2nd in both lists, chunk 0 is 1st in only one: agreement should win
    hits = rrf_fuse(chunks, bm25_ranked=[0, 2, 1], vec_ranked=[3, 2, 1])
    assert hits[0].chunk.id == "2"
    assert hits[0].bm25_rank == 2 and hits[0].vector_rank == 2


def test_tokenize_handles_plurals_and_possessives():
    assert tokenize("Banker's deadlocks") == ["banker", "deadlock"]
    assert "the" not in tokenize("what is the TLB")


def test_bm25_finds_exact_acronyms(engine):
    hits = engine.retrieve("TLB", mode="bm25", rerank=False)
    assert "look-aside" in hits[0].chunk.text


def test_hybrid_finds_the_right_section(engine):
    hits = engine.retrieve("what are the conditions needed for a deadlock to happen?")
    assert any("circular wait" in h.chunk.text for h in hits[:3])


def test_doc_type_filter(engine):
    hits = engine.retrieve("deadlock", doc_type="exam")
    assert hits and all(h.chunk.doc_type == "exam" for h in hits)


def test_reingesting_a_file_replaces_it(engine, samples):
    before = len(engine.index.chunks)
    engine.ingest_path(samples / "os-past-paper-2079.pdf")
    assert len(engine.index.chunks) == before


def test_index_roundtrip(engine, settings):
    loaded = Index.load(settings.index_dir, engine.embedder)
    assert len(loaded.chunks) == len(engine.index.chunks)
    a = engine.index.search("paging frames", SearchConfig())
    b = loaded.search("paging frames", SearchConfig())
    assert [h.chunk.id for h in a] == [h.chunk.id for h in b]
