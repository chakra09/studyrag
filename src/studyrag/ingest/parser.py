"""Turn PDFs (and markdown/txt notes) into a flat list of Blocks.

The point of this module is to *not* lose structure. A naive
`page.get_text()` throws away which lines are headings and mangles tables
into word soup, and then retrieval quality falls off a cliff on anything
table-heavy (scheduling comparisons, complexity tables, marking schemes...).

What it does per page:
  1. find tables with PyMuPDF's table finder and emit them as markdown
  2. read the remaining text spans, and guess headings from font size / bold
  3. if a page has basically no text layer, assume it's a scan and OCR it
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import pymupdf

from studyrag.models import Block

log = logging.getLogger(__name__)

# a page with fewer chars than this but with images is treated as scanned
SCANNED_PAGE_CHARS = 25
PAGE_NUMBER = re.compile(r"(page\s*)?\d+(\s*(/|of)\s*\d+)?")


def parse_file(path: Path, ocr: bool = True, ocr_lang: str = "eng") -> list[Block]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, ocr=ocr, ocr_lang=ocr_lang)
    if suffix in {".md", ".markdown", ".txt"}:
        return parse_markdown(path.read_text(encoding="utf-8", errors="ignore"))
    raise ValueError(f"don't know how to parse {path.name}")


# ---------------------------------------------------------------- PDF


def parse_pdf(path: Path, ocr: bool = True, ocr_lang: str = "eng") -> list[Block]:
    doc = pymupdf.open(path)
    pages = []
    for page in doc:
        textpage = None
        if ocr and _looks_scanned(page):
            textpage = _ocr_textpage(page, ocr_lang)
        pages.append((page, textpage))

    body_size, heading_sizes = _font_profile(pages)

    blocks: list[Block] = []
    for page, textpage in pages:
        pno = page.number + 1
        items = []  # (y position, block) so tables land between the right paragraphs
        table_boxes = []
        # table detection only works on a real text layer
        if textpage is None:
            for tbl in _find_tables(page):
                md = _table_to_markdown(tbl)
                if md:
                    items.append((tbl.bbox[1], Block(page=pno, kind="table", text=md)))
                    table_boxes.append(pymupdf.Rect(tbl.bbox))

        for y, b in _page_text_blocks(page, textpage, body_size, heading_sizes, table_boxes):
            b.page = pno
            items.append((y, b))
        items.sort(key=lambda it: it[0])
        blocks += [b for _, b in items]
    doc.close()
    return _merge_wrapped_headings(blocks)


def _looks_scanned(page) -> bool:
    text = page.get_text("text").strip()
    return len(text) < SCANNED_PAGE_CHARS and bool(page.get_images())


def _ocr_textpage(page, lang: str):
    try:
        return page.get_textpage_ocr(language=lang, dpi=300, full=True)
    except Exception as e:  # tesseract not installed, missing tessdata, etc.
        log.warning("OCR failed on page %s (%s), skipping it", page.number + 1, e)
        return None


def _find_tables(page):
    try:
        return page.find_tables().tables
    except Exception as e:
        log.debug("table finder failed on page %s: %s", page.number + 1, e)
        return []


def _table_to_markdown(tbl) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in tbl.extract()]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _spans(page, textpage):
    d = page.get_text("dict", textpage=textpage) if textpage else page.get_text("dict")
    for block in d["blocks"]:
        if block.get("type") != 0:
            continue
        yield block


def _font_profile(pages) -> tuple[float, list[float]]:
    """Body text size = the size most characters are written in.
    Anything noticeably bigger is a heading size."""
    sizes: Counter = Counter()
    for page, tp in pages:
        for block in _spans(page, tp):
            for line in block["lines"]:
                for s in line["spans"]:
                    sizes[round(s["size"], 1)] += len(s["text"].strip())
    if not sizes:
        return 11.0, []
    body = sizes.most_common(1)[0][0]
    bigger = sorted({sz for sz in sizes if sz >= body * 1.15}, reverse=True)
    return body, bigger[:3]  # three heading levels is plenty for notes


def _page_text_blocks(page, textpage, body_size, heading_sizes, table_boxes):
    out = []
    for block in _spans(page, textpage):
        bbox = pymupdf.Rect(block["bbox"])
        if any(bbox.intersects(tb) for tb in table_boxes):
            continue  # already emitted as a table

        lines = []
        level = 0
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            size = max(s["size"] for s in spans)
            bold = all(s["flags"] & 16 or "Bold" in s["font"] for s in spans)
            lvl = _heading_level(text, size, bold, body_size, heading_sizes)
            lines.append((text, lvl))
            level = level or lvl

        if not lines:
            continue
        if len(lines) == 1 and PAGE_NUMBER.fullmatch(lines[0][0].lower()):
            continue  # header/footer page numbers are just noise for retrieval
        # a block is a heading only if every line in it looks like one
        if all(lvl for _, lvl in lines):
            out.append((bbox.y0, Block(page=0, kind="heading", text=" ".join(t for t, _ in lines), level=level)))
        else:
            out.append((bbox.y0, Block(page=0, kind="text", text=_join_lines([t for t, _ in lines]))))
    return out


def _heading_level(text, size, bold, body_size, heading_sizes) -> int:
    words = text.split()
    if not words or len(words) > 14 or text.endswith((".", ",", ";")):
        return 0
    if PAGE_NUMBER.fullmatch(text.lower()):
        return 0
    for i, hs in enumerate(heading_sizes):
        if abs(size - hs) < 0.3:
            return i + 1
    if bold and size >= body_size - 0.2 and len(words) <= 8:
        return len(heading_sizes) + 1
    return 0


def _join_lines(lines: list[str]) -> str:
    # undo hyphenation at line breaks ("sched-\nuling" -> "scheduling")
    text = ""
    for ln in lines:
        if text.endswith("-") and ln[:1].islower():
            text = text[:-1] + ln
        else:
            text = f"{text} {ln}" if text else ln
    return re.sub(r"\s+", " ", text).strip()


def _merge_wrapped_headings(blocks: list[Block]) -> list[Block]:
    # long headings sometimes come out as two consecutive heading blocks
    merged: list[Block] = []
    for b in blocks:
        prev = merged[-1] if merged else None
        if (
            prev
            and b.kind == prev.kind == "heading"
            and b.level == prev.level
            and b.page == prev.page
            and not re.match(r"^(\d+(\.\d+)*|[A-Z]\.|Q\.?\s*\d+)\s", b.text)
        ):
            prev.text = f"{prev.text} {b.text}"
            continue
        merged.append(b)
    return merged


# ---------------------------------------------------------------- markdown


def parse_markdown(text: str) -> list[Block]:
    """Markdown has no pages, so we fake one page per top-level section.
    Good enough for citations like "notes.md, p. 3"."""
    blocks: list[Block] = []
    page = 1
    para: list[str] = []
    table: list[str] = []

    def flush():
        if para:
            blocks.append(Block(page=page, kind="text", text=" ".join(para).strip()))
            para.clear()
        if table:
            blocks.append(Block(page=page, kind="table", text="\n".join(table)))
            table.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            if level == 1 and blocks:
                page += 1
            blocks.append(Block(page=page, kind="heading", text=m.group(2).strip(), level=level))
        elif line.lstrip().startswith("|"):
            if para:
                blocks.append(Block(page=page, kind="text", text=" ".join(para)))
                para.clear()
            table.append(line.strip())
        elif not line.strip():
            flush()
        else:
            if table:
                flush()
            para.append(line.strip())
    flush()
    return blocks
