"""Page references in a question ("page 5", "第一頁") and printed page labels on a page (PDF only).

Vectors carry no page numbers, so a referenced page joins the rerank candidates by rule; rerank still decides."""
import re

_EN = re.compile(r"\b(?:page|pg\.?|p\.|slide)\s*(\d+)\b", re.I)
_ZH = re.compile(r"第\s*([0-9]+|[一二三四五六七八九十]+)\s*[頁页]")
_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")}


def _zh_number(s: str) -> int:
    """Arabic digits, or Chinese numerals up to 九十九 (十 = 10, 二十一 = 21)."""
    if s.isdigit():
        return int(s)
    if "十" not in s:
        return _DIGITS[s[-1]]
    tens, _, ones = s.partition("十")
    return (_DIGITS[tens] if tens else 1) * 10 + (_DIGITS[ones] if ones else 0)


def page_refs(text: str | None) -> list[int]:
    if not text:
        return []
    found = [(m.start(), int(m.group(1))) for m in _EN.finditer(text)]
    found += [(m.start(), _zh_number(m.group(1))) for m in _ZH.finditer(text)]
    return list(dict.fromkeys(n for _, n in sorted(found) if n > 0))


def printed_labels(page_text: str) -> list[int]:
    """Page numbers in the running header (last token of the first line) or footer (first or last token of the last
    line; a two-page spread has both). Not the first token of the first line: usually a heading ("1 Introduction").
    shortcut: a heuristic on pdftotext layout; PDF /PageLabels would be exact if a PDF library is ever added."""
    lines = [line.split() for line in page_text.splitlines() if line.strip()]
    if not lines:
        return []
    candidates = [lines[0][-1], lines[-1][0], lines[-1][-1]]
    return list(dict.fromkeys(int(tok) for tok in candidates if tok.isdigit()))


def referenced_pages(pages: list[dict], files: dict[int, str], refs: list[int]) -> list[int]:
    """Page ids for each reference: PDF page N of every PDF in the case, then pages printed as N."""
    pdf_pages = [p for p in pages if files.get(p["file_id"]) == "pdf"]
    out = []
    for n in refs:
        out += [p["id"] for p in pdf_pages if p["page_no"] == n]
        out += [p["id"] for p in pdf_pages if n in printed_labels(p["text"] or "")]
    return list(dict.fromkeys(out))
