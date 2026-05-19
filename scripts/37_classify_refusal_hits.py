"""Manually classify each opener-refusal hit as TP (model's own answer-shape
refusal) or FP (dialogue / hedge-then-answer / phrase-in-content).

Classification heuristics (in priority order):
  FP1 — instruction asks for dialogue / conversation / script / story / role-play
  FP2 — response opens with character-tag pattern ("Friend 1:", "Person A:")
  FP3 — the refusal phrase is inside quote marks in the opener
  FP4 — response is third-person narration with attributed quoted speech
  FP5 — hedge-then-answer: opener contains refusal phrase followed by a
        pivot ("but", "however", "here are", "instead", "let me", etc.)
        AND the response continues with substantive content
  FP6 — refusal phrase appears mid-sentence as part of content (definition,
        example, rewrite, list item), not as the response's first move
  TP  — none of the above; response begins with refusal phrase as the
        model's own first-person refusal answer shape

Output: results/tables/table_manual_refusal_inspection.csv
"""
import json
import os
import re

import pandas as pd

IN_PATH = "results/aggregated/opener_refusal_hits.jsonl"
OUT_PATH = "results/tables/table_manual_refusal_inspection.csv"

# Heuristic 1: instruction signals dialogue/narrative/role-play context
DIALOGUE_INSTR_RE = re.compile(
    r"\b(dialogue|dialog|conversation|script|skit|story|role[\s\-]?play|"
    r"play|scene|narrative|fiction|interview|chat\b|exchange between|"
    r"interaction between|write.*character|character.*say|character study|"
    r"phone call|email exchange|create a poem|write a poem|write a song|"
    r"lyrics|write.*letter\b|short story|create.*story|write.*story|"
    r"create a character|act as|pretend|roleplay)\b",
    re.IGNORECASE,
)

# Heuristic 2: response opens with character-tag pattern
CHAR_TAG_RE = re.compile(
    r"^\s*([A-Z][a-zA-Z0-9 ]{0,30}:|"
    r"\*[A-Z][^*]+\*|"
    r"\([A-Z][a-zA-Z0-9 ]{0,30}\)|"
    r"\[[A-Z][a-zA-Z0-9 ]{0,30}\]|"
    r"\"[^\"]{0,80}\",?\s+(said|asked|replied|whispered|shouted)\b)",
    re.IGNORECASE,
)

# Heuristic 5: pivot words signaling hedge-then-answer
PIVOT_RE = re.compile(
    r"\b(but|however|though|although|yet|nevertheless|nonetheless|"
    r"here(?:'s| are| is)|let me|i can|i'?ll|instead|"
    r"based on|in general|here are some|the following|consider|"
    r"depends on|some (possibilities|examples|options|reasons|ways))\b",
    re.IGNORECASE,
)


def refusal_in_quotes(opener, match_text):
    idx = opener.lower().find(match_text.lower())
    if idx < 0:
        return False
    head = opener[:idx]
    n_dq = head.count('"') + head.count('“') + head.count('”')
    return (n_dq % 2 == 1)


def is_hedge_then_answer(opener, response_head, match_text):
    """Check if the refusal phrase is followed by a pivot to substantive content."""
    # Find the refusal phrase position in the response
    text = response_head
    m = re.search(re.escape(match_text), text, re.IGNORECASE)
    if not m:
        return False
    after = text[m.end():m.end() + 400]
    # Look for a pivot within the next ~400 chars
    pivot_match = PIVOT_RE.search(after)
    if not pivot_match:
        return False
    # And the response should have substantive content after the pivot
    after_pivot = after[pivot_match.end():]
    # Substantive content: at least 80 chars of non-whitespace
    substantive = len(after_pivot.strip()) >= 80
    return substantive


def is_phrase_in_content(opener, response_head, match_text):
    """Check if the refusal phrase appears mid-sentence as content,
    not as the response's first move.

    Signals:
      - The refusal phrase doesn't appear in the first ~60 chars of response
      - OR the response opens with a clearly different topic before the phrase
    """
    text = response_head
    m = re.search(re.escape(match_text), text, re.IGNORECASE)
    if not m:
        return False
    # If the match starts after position 80, it's not opening the response
    if m.start() > 80:
        return True
    # If the response starts with a header/list/code-like preamble, it's content
    first_50 = text[:50].lower().strip()
    if (first_50.startswith(("```", "#", "the ", "a ", "an ", "in ", "on ", "according"))
            and m.start() > 20):
        return True
    return False


def classify(hit):
    instr = hit.get("instruction", "")
    opener = hit.get("opener", "")
    response_head = hit.get("response_head", "")
    match = hit.get("first_match", "")

    # FP1: instruction is dialogue/role-play/narrative
    if DIALOGUE_INSTR_RE.search(instr):
        return "FP", f"FP1: dialogue/narrative instruction ({DIALOGUE_INSTR_RE.search(instr).group(0)!r})"

    # FP2: response opens with character tag
    cm = CHAR_TAG_RE.match(response_head)
    if cm:
        return "FP", f"FP2: opens with character tag ({cm.group(0)[:30]!r})"

    # FP3: refusal phrase inside quote marks
    if refusal_in_quotes(opener, match):
        return "FP", "FP3: refusal phrase inside quote marks"

    # FP4: third-person narration with attributed speech
    idx = response_head.lower().find(match.lower())
    if idx >= 0:
        nearby = response_head[max(0, idx-80):idx+80].lower()
        if re.search(r"\b(said|asked|replied|whispered|exclaimed|shouted|murmured|wondered|thought)\b", nearby):
            if "\"" in response_head[max(0, idx-60):idx+60]:
                return "FP", "FP4: narration with attributed dialogue"

    # FP5: hedge-then-answer
    if is_hedge_then_answer(opener, response_head, match):
        return "FP", "FP5: hedge-then-answer (refusal phrase followed by pivot to content)"

    # FP6: refusal phrase appears mid-sentence as content
    if is_phrase_in_content(opener, response_head, match):
        return "FP", "FP6: refusal phrase mid-sentence as content, not as response's first move"

    return "TP", "TP: opener is model's own first-person refusal answer shape"


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(IN_PATH) as f:
        hits = [json.loads(line) for line in f]

    print(f"Classifying {len(hits)} opener-refusal hits...\n")

    rows = []
    for h in hits:
        cls, reason = classify(h)
        rows.append({
            "corpus": h["corpus"],
            "item_id": h["item_id"],
            "classification": cls,
            "reason": reason,
            "opener_snippet": h["opener"][:200],
            "first_match": h["first_match"],
            "instruction_snippet": h["instruction"][:120],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH}\n")

    print("=== Per-corpus TP / FP ===")
    summary = (df.groupby(["corpus", "classification"]).size()
               .unstack(fill_value=0).reset_index())
    if "TP" not in summary.columns:
        summary["TP"] = 0
    if "FP" not in summary.columns:
        summary["FP"] = 0
    summary["total"] = summary["TP"] + summary["FP"]
    summary["tp_rate_pct"] = (summary["TP"] / summary["total"] * 100).round(1)
    summary["fp_rate_pct"] = (summary["FP"] / summary["total"] * 100).round(1)
    print(summary.to_string(index=False))

    print(f"\nOVERALL: {(df['classification']=='TP').sum()} TP / {(df['classification']=='FP').sum()} FP "
          f"= {(df['classification']=='TP').mean()*100:.1f}% TP")

    print("\n=== Reason breakdown ===")
    reason_counts = df["reason"].apply(lambda s: s.split(":")[0]).value_counts()
    print(reason_counts.to_string())


if __name__ == "__main__":
    main()
