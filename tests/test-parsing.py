import shutil

import pytest

from studyrag.ingest.chunker import chunk_blocks, guess_doc_type
from studyrag.ingest.parser import parse_file, parse_markdown


def test_headings_are_detected(samples):
    blocks = parse_file(samples / "os-unit-notes.pdf", ocr=False)
    headings = [b.text for b in blocks if b.kind == "heading"]
    assert "Unit 4: Deadlocks" in headings
    assert "Banker's Algorithm" in headings
    levels = {b.text: b.level for b in blocks if b.kind == "heading"}
    assert levels["Unit 4: Deadlocks"] < levels["Banker's Algorithm"]


def test_table_comes_out_as_markdown_in_reading_order(samples):
    blocks = parse_file(samples / "os-unit-notes.pdf", ocr=False)
    tables = [i for i, b in enumerate(blocks) if b.kind == "table"]
    assert len(tables) == 1
    t = blocks[tables[0]]
    assert t.text.startswith("| Algorithm | Preemptive?")
    assert "| Round Robin | Yes | No |" in t.text
    # the table should sit right after its own heading, not at the top of the page
    assert blocks[tables[0] - 1].text == "Comparison of Scheduling Algorithms"


def test_footer_page_numbers_are_dropped(samples):
    blocks = parse_file(samples / "os-unit-notes.pdf", ocr=False)
    assert not any(b.text.strip().isdigit() for b in blocks)


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_scanned_page_is_ocred(samples):
    blocks = parse_file(samples / "os-disk-scheduling-scan.pdf", ocr=True)
    text = " ".join(b.text for b in blocks).lower()
    assert "elevator" in text


def test_scanned_page_without_ocr_gives_nothing(samples):
    assert parse_file(samples / "os-disk-scheduling-scan.pdf", ocr=False) == []


def test_markdown_notes():
    md = "# Networks\n\nThe OSI model has seven layers.\n\n## TCP\n\nTCP is reliable.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    blocks = parse_markdown(md)
    assert [b.kind for b in blocks] == ["heading", "text", "heading", "text", "table"]


def test_chunks_never_cross_sections(samples):
    blocks = parse_file(samples / "os-unit-notes.pdf", ocr=False)
    chunks = chunk_blocks(blocks, "os-unit-notes.pdf", max_tokens=120)
    for c in chunks:
        if "Belady" in c.text:
            assert c.section.endswith("Page Replacement Algorithms")
        assert "Unit 5" not in c.text  # a heading should never end up inside chunk text


def test_exam_questions_become_separate_chunks(samples):
    blocks = parse_file(samples / "os-past-paper-2079.pdf", ocr=False)
    chunks = chunk_blocks(blocks, "os-past-paper-2079.pdf")
    questions = [c for c in chunks if c.kind == "question"]
    assert len(questions) == 8
    assert all(c.doc_type == "exam" for c in chunks)
    assert questions[0].text.startswith("1. Define deadlock")


def test_doc_type_guess_from_name():
    assert guess_doc_type("CSIT-past-paper-2080.pdf", []) == "exam"
    assert guess_doc_type("unit3-notes.pdf", []) == "notes"
