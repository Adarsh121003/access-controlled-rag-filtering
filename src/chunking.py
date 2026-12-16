"""Word-based chunking: close at max_words, cut back to the last sentence end if min_words remain."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENT_END = re.compile(r"[.!?][\"')\]]*$")


@dataclass(frozen=True)
class Span:
    start: int
    end: int


def _words_with_flags(text: str) -> list[tuple[int, int, bool]]:
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    out = []
    for i, (s, e) in enumerate(words):
        sent_end = bool(_SENT_END.search(text[s:e]))
        if i + 1 < len(words) and "\n" in text[e : words[i + 1][0]]:
            sent_end = True
        if i + 1 == len(words):
            sent_end = True
        out.append((s, e, sent_end))
    return out


def chunk_spans(text: str, max_words: int = 100, min_words: int = 60) -> list[Span]:
    words = _words_with_flags(text)
    spans: list[Span] = []
    i = 0
    n = len(words)
    while i < n:
        j = min(i + max_words, n)
        if j < n:
            cut = None
            for k in range(j - 1, i + min_words - 2, -1):
                if words[k][2]:
                    cut = k + 1
                    break
            if cut is not None and cut - i >= min_words:
                j = cut
        spans.append(Span(words[i][0], words[j - 1][1]))
        i = j
    return spans


def sentence_spans(text: str) -> list[Span]:
    words = _words_with_flags(text)
    spans, start = [], None
    for s, e, end in words:
        if start is None:
            start = s
        if end:
            spans.append(Span(start, e))
            start = None
    return spans
