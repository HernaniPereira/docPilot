import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

MARGIN = 0.10  # top and bottom 10% of the page
MIN_PAGES = 2  # a margin line must repeat on at least this many pages


@dataclass
class Block:
    text: str
    page: int | None  # 1-based page number (None for Markdown files)
    section: str | None  # nearest heading, e.g. "Contas de depósito > Manutenção"
    kind: str = "text"  # text | table | heading


def _normalize(line: str) -> str:
    """'Pág. 5 /22' and 'Pág. 6 /22' become the same key: 'Pág. # /#'."""
    return re.sub(r"\d+", "#", line)


def _page_lines(page) -> list[tuple[str, bool]]:
    """Return (line, in_margin) for every non-empty line on the page."""
    height = page.rect.height
    lines = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        in_margin = y1 < MARGIN * height or y0 > (1 - MARGIN) * height
        for line in text.splitlines():
            line = line.strip()
            if line:
                lines.append((line, in_margin))
    return lines


def parse_pymupdf(path) -> list[Block]:
    with pymupdf.open(path) as doc:
        pages = [_page_lines(page) for page in doc]

    # Pass 1: on how many pages does each margin line appear?
    margin_counts = Counter()
    for lines in pages:
        margin_counts.update({_normalize(line) for line, in_margin in lines if in_margin})
    repeated = {line for line, n in margin_counts.items() if n >= MIN_PAGES}

    # Pass 2: rebuild each page without the repeated margin lines.
    blocks = []
    removed = Counter()
    for page_number, lines in enumerate(pages, start=1):
        kept = []
        for line, in_margin in lines:
            if in_margin and _normalize(line) in repeated:
                removed[_normalize(line)] += 1
            else:
                kept.append(line)
        if len("".join(kept)) < 20:
            print(f"warning: page {page_number} has almost no text (scanned?)")
        blocks.append(Block(text="\n".join(kept), page=page_number, section=None))

    for line, n in removed.most_common():
        print(f"removed ({n}x): {line}")
    return blocks


def parse_docling(path) -> list[Block]:
    # Imported here so PyMuPDF-only runs don't pay Docling's slow startup.
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import DocItemLabel, TableItem

    doc = DocumentConverter().convert(path).document

    blocks = []
    section = None
    # iterate_items() walks the body in reading order. Page headers and
    # footers are labelled by Docling's layout model and skipped below.
    for item, _level in doc.iterate_items():
        label = getattr(item, "label", None)
        if label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
            continue

        page = item.prov[0].page_no if getattr(item, "prov", None) else None

        if isinstance(item, TableItem):
            blocks.append(Block(text=item.export_to_markdown(doc=doc), page=page, section=section, kind="table"))
        elif label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER):
            section = item.text
            blocks.append(Block(text=item.text, page=page, section=section, kind="heading"))
        elif getattr(item, "text", "").strip():
            blocks.append(Block(text=item.text, page=page, section=section))

    return blocks
