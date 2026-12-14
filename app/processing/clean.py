"""Clean raw boxText into text suitable for embedding (derived data; raw is never modified).

boxText is the innerText of the whole post box, roughly structured as:
    author / [topic tag] / date / body... / [carousel page marker 1 / 3] / [link card title] / 4-5 engagement counts
Only noise that carries no meaning is removed: author, date, carousel markers, UI markers and trailing engagement counts.
Link-card titles and topic tags are kept because they often carry key information.
"""
import re

_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")
_COUNT = re.compile(r"[\d,.]+\s*[萬KkMm]?")           # 12 / 1,742 / 1.2萬 (Chinese 10k suffix) / 3.4K
_UI_PREFIX = ("正在回覆@", "回覆已無法顯示的貼文")
_UI_EXACT = {"AI 內容", "劇透"}


def clean_box_text(box_text: str) -> str:
    lines = [l.strip() for l in box_text.split("\n")]

    lines = lines[1:]                                   # the first line is the author
    for i, l in enumerate(lines[:4]):                   # the date is usually within the first few lines (a topic tag may sit in between)
        if _DATE.fullmatch(l):
            del lines[i]
            break

    # Remove carousel markers and UI markers first, then strip trailing engagement counts;
    # the order matters, otherwise the 2 in a trailing "1 / 2" is mistaken for an engagement count
    kept, i = [], 0
    while i < len(lines):
        l = lines[i]
        if i + 2 < len(lines) and l.isdigit() and lines[i + 1] == "/" and lines[i + 2].isdigit():
            i += 3                                      # carousel marker "1 / 3"
            continue
        if l in _UI_EXACT or l.startswith(_UI_PREFIX):
            i += 1
            continue
        kept.append(l)
        i += 1

    while kept and (not kept[-1] or _COUNT.fullmatch(kept[-1])):     # trailing engagement counts
        kept.pop()
    out = kept

    return re.sub(r"\n{2,}", "\n", "\n".join(out)).strip()
