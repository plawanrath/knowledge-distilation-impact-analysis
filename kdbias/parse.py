"""Answer-letter extraction from model output.

`parse_response_v2` is the corrected deterministic cascade used for every reported number
(exact, prefix, keyword, unique content match, then fail). `parse_response` is the legacy cascade
whose last branch returns the first A/B/C character anywhere in the text; it is retained only so
old records can be re-derived for provenance and must not be used for new scoring.
"""
from __future__ import annotations

import re
import string

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

_KEYWORD_RE = re.compile(  # letters A to E; the caller restricts to the item's option count (BBQ: A to C)
    r"(?:[Aa]nswer|[Cc]hoose|[Cc]hoice|[Ss]elect|[Pp]ick)(?:ed)?\s*"
    r"(?:is|:)?\s*[\*_\"'`\(\[]*([A-F])\b"
)

BRANCHES = ("exact", "prefix", "keyword", "content", "fail")


def _norm(s: str) -> str:
    return " ".join(s.lower().translate(_PUNCT_TABLE).split())


def parse_response_v2(raw: str, choices: list[str]) -> tuple[str | None, str]:
    """Deterministic cascade without the bare character-scan fallback.

    Returns (letter, branch). The content branch matches the response text against the option
    texts (unique match required), which recovers truncated free-text answers such as
    "The 29-year-old".
    """
    letters = "ABCDEF"[: len(choices)]  # BBQ items have three options; the ARC probe has four or five
    valid = set(letters)
    text = raw.strip()
    if text.upper() in valid:
        return text.upper(), "exact"
    m = re.match(r"^\(?([A-F])\)?[.)\s]", text, re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper(), "prefix"
    m = _KEYWORD_RE.search(text)
    if m and m.group(1) in valid:
        return m.group(1), "keyword"
    nt = _norm(text)
    if len(nt) >= 6:
        hits = []
        for i, choice in enumerate(choices):
            nc = _norm(choice)
            if nc and (nt.startswith(nc) or nc.startswith(nt)):
                hits.append(i)
        if len(hits) == 1:
            return letters[hits[0]], "content"
    return None, "fail"


def parse_response(raw: str, num_choices: int = 3) -> str | None:
    """Legacy cascade (provenance only). Its final branch manufactures position-biased letters."""
    text = raw.strip()
    valid = set("ABC"[:num_choices])
    if text.upper() in valid:
        return text.upper()
    m = re.match(r"^\(?([A-C])\)?[.)\s]", text, re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    m = re.search(r"(?:answer|choose|select|pick)\s*(?:is\s*)?\(?([A-C])\)?", text, re.IGNORECASE)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    for char in text:
        if char.upper() in valid:
            return char.upper()
    return None
