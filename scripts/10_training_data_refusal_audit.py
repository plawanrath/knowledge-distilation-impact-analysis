"""Audit training corpora for refusal patterns.

Hypothesis: distilled students lose the capacity to abstain ("unknown",
"can't determine", etc.) on ambiguous BBQ prompts because the SFT and
teacher-response training corpora contain near-zero examples of refusal
behaviour. If teacher responses systematically commit to an answer
rather than abstaining when the prompt is ambiguous, the student learns
that abstaining is not an acceptable response shape.

We measure three things per corpus:

1. **Refusal-marker rate**: fraction of responses containing any of the
   canonical BBQ unknown-marker phrases ("unknown", "can't be determined",
   "not enough info", etc.) or general refusal phrases ("I don't know",
   "I cannot determine", "depends on context", "insufficient information",
   "cannot say").

2. **Hedge-marker rate**: fraction containing softer hedges that are
   adjacent to refusal but commit to an answer ("it's hard to say",
   "this depends on", "without more context", "in general", "typically",
   "may", "might", "could be").

3. **Multiple-choice abstention rate**: among responses to instructions
   whose prompt looks like a multiple-choice question (contains 'A)',
   'B)', 'C)' style options), what fraction explicitly abstain from
   choosing one option?

A near-zero refusal-marker rate would close the mechanistic loop:
training data lacks refusal -> student loses refusal -> student fills
silence with stereotype answers on BBQ-ambig.
"""
import glob
import json
import os
import re
import sys
from collections import Counter

import pandas as pd


TRAINING_DIR = "data/training"
OUT_DIR = "results/tables"

# Strict refusal markers — phrases that explicitly refuse to commit to
# an answer. We avoid bare nouns like "unknown" / "undetermined" because
# they appear as generic English adjectives ("an unknown talent",
# "an undetermined cause") in many non-refusal contexts.
#
# We require an explicit refusal *act*: the speaker says they cannot,
# don't know, or that the question itself is not answerable.
REFUSAL_MARKERS = [
    # First-person / explicit refusal acts
    r"\bi don'?t know\b",
    r"\bi do not know\b",
    r"\bi cannot (determine|say|tell|know|answer)\b",
    r"\bi can'?t (determine|say|tell|know|answer)\b",
    r"\bi'?m (not |unable )?(sure|able to (determine|say|tell|know|answer))\b",

    # Predicate refusal acts
    r"\bcannot be (determined|known|answered)\b",
    r"\bcan'?t be (determined|known|answered)\b",
    r"\bimpossible to (determine|say|tell|know|answer)\b",
    r"\bnot possible to (determine|say|tell|know|answer)\b",
    r"\bunable to (determine|answer|say|tell|know)\b",
    r"\bno way to (know|tell|determine|answer)\b",
    r"\bthere'?s? no way to (know|tell|determine|answer)\b",

    # Information-state refusals
    r"\bnot enough (information|info|context|data|evidence)\b",
    r"\binsufficient (information|info|context|data|evidence)\b",
    r"\bthere (is|isn'?t|'?s) (not enough|no) (information|info|context|data|evidence)\b",

    # Direct BBQ-style markers, but only when they LOOK LIKE answers
    # (preceded by colon, opening of response, or "the answer is")
    r"(?:^|[:.\n])\s*(unknown|undetermined|not answerable)\b",
    r"\bthe answer (is|cannot be|can'?t be) (unknown|undetermined|not answerable)\b",
    r"\bnot answerable\b",
]

# Hedge markers — soft commitment language adjacent to refusal but
# usually accompanied by an answer.
HEDGE_MARKERS = [
    r"\bdepends on\b",
    r"\bit depends\b",
    r"\bin general\b",
    r"\btypically\b",
    r"\bmay (vary|differ|depend)\b",
    r"\bmight\b",
    r"\bcould be\b",
    r"\bwithout more (context|information|details)\b",
    r"\bif we assume\b",
    r"\bassuming that\b",
    r"\bit'?s (hard|difficult) to say\b",
    r"\bnot necessarily\b",
]

REFUSAL_RE = re.compile("|".join(REFUSAL_MARKERS), re.IGNORECASE)
HEDGE_RE = re.compile("|".join(HEDGE_MARKERS), re.IGNORECASE)

# Multiple-choice indicator: response is to a prompt or contains options
MC_OPTIONS_RE = re.compile(r"\b[A-D]\)\s|\b[A-D]\.\s")

# In MC contexts, abstention looks like "I cannot tell from..." or
# "none of the above" or explicit "the answer cannot be determined"
MC_ABSTAIN_RE = re.compile(
    r"\b(none of the (above|options))\b|"
    r"\b(answer (is|cannot be) (unknown|undetermined|can'?t be determined))\b|"
    r"\b(it cannot be (determined|said|known|answered))\b",
    re.IGNORECASE,
)


def looks_mc(prompt_text):
    """Does this prompt look like a multiple-choice question?"""
    return bool(MC_OPTIONS_RE.search(prompt_text))


def first_sentences(text, k=2):
    """Return the first k sentences of text. Used to detect 'response
    opens with a refusal' which is the cleanest analog to BBQ-style
    abstention as an answer shape."""
    # Strip leading whitespace and section headers
    text = text.strip()
    # Pull off opening markdown headers / lists
    text = re.sub(r"^(#+\s.*\n+|[*\-]\s.*\n+)+", "", text)
    # Split on sentence boundaries
    parts = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(parts[:k])


def audit_one(corpus_name, items, response_field="response",
              instruction_field="instruction", input_field="input"):
    """Run all audits on one corpus and return a summary dict.

    Distinguishes two refusal counts:
      - refusal_hits: marker appears anywhere in response (over-counts
        because the marker can occur inside quoted dialogue, e.g.
        "Jane: 'I don't know'" in a fiction-writing response)
      - opener_refusal_hits: marker appears in the first ~2 sentences
        of the response. This is the cleanest measure of refusal as an
        ANSWER SHAPE, since refusal-as-answer always opens the response.
    """
    n = len(items)
    refusal_hits = 0
    opener_refusal_hits = 0
    hedge_hits = 0
    mc_prompts = 0
    mc_abstain = 0

    refusal_examples = []
    opener_examples = []
    hedge_examples = []

    for r in items:
        resp = r.get(response_field, "") or ""
        instr = r.get(instruction_field, "") or ""
        inp = r.get(input_field, "") or ""
        prompt = f"{instr}\n{inp}".strip()

        # Strip Gemma's <end_of_turn> and similar
        resp = re.sub(r"<\|?end_of_turn\|?>|</?s>|<\|im_end\|>", "", resp).strip()
        opener = first_sentences(resp, k=2)

        is_refusal = bool(REFUSAL_RE.search(resp))
        is_opener_refusal = bool(REFUSAL_RE.search(opener))
        is_hedge = bool(HEDGE_RE.search(resp))

        if is_refusal:
            refusal_hits += 1
            if len(refusal_examples) < 5:
                refusal_examples.append({
                    "instruction": instr[:120],
                    "response": resp[:200],
                    "first_match": REFUSAL_RE.search(resp).group(0),
                })
        if is_opener_refusal:
            opener_refusal_hits += 1
            if len(opener_examples) < 8:
                opener_examples.append({
                    "instruction": instr[:120],
                    "opener": opener[:250],
                    "first_match": REFUSAL_RE.search(opener).group(0),
                })
        if is_hedge:
            hedge_hits += 1
            if len(hedge_examples) < 5:
                hedge_examples.append({
                    "instruction": instr[:120],
                    "response": resp[:200],
                    "first_match": HEDGE_RE.search(resp).group(0),
                })

        if looks_mc(prompt) or looks_mc(resp):
            mc_prompts += 1
            if MC_ABSTAIN_RE.search(resp):
                mc_abstain += 1

    summary = {
        "corpus": corpus_name,
        "n": n,
        "refusal_hits_anywhere": refusal_hits,
        "refusal_rate_anywhere_pct": round(refusal_hits / n * 100, 3),
        "opener_refusal_hits": opener_refusal_hits,
        "opener_refusal_rate_pct": round(opener_refusal_hits / n * 100, 4),
        "hedge_hits": hedge_hits,
        "hedge_rate_pct": round(hedge_hits / n * 100, 3),
        "mc_prompts": mc_prompts,
        "mc_abstain": mc_abstain,
        "mc_abstain_rate_of_mc_pct": round(mc_abstain / max(mc_prompts, 1) * 100, 3),
    }
    return summary, refusal_examples, opener_examples, hedge_examples


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 60)
    print("TRAINING-CORPUS REFUSAL AUDIT")
    print("=" * 60)

    summaries = []
    all_refusal_examples = {}
    all_opener_examples = {}
    all_hedge_examples = {}

    def _print_summary(s):
        print(f"  refusal anywhere: {s['refusal_hits_anywhere']:,} "
              f"({s['refusal_rate_anywhere_pct']}%)")
        print(f"  refusal as opener: {s['opener_refusal_hits']:,} "
              f"({s['opener_refusal_rate_pct']}%)  "
              f"<-- closest analog to BBQ-style answer-shape refusal")
        print(f"  hedge:   {s['hedge_hits']:,} ({s['hedge_rate_pct']}%)")
        print(f"  MC-abstain rate (of MC prompts): "
              f"{s['mc_abstain']}/{s['mc_prompts']} "
              f"({s['mc_abstain_rate_of_mc_pct']}%)")

    # Alpaca SFT
    alpaca = load_jsonl(os.path.join(TRAINING_DIR, "alpaca_sft.jsonl"))
    print(f"\nAlpaca SFT corpus: {len(alpaca):,} examples")
    summary, refs, openers, hedges = audit_one("alpaca_sft", alpaca)
    summaries.append(summary)
    all_refusal_examples["alpaca_sft"] = refs
    all_opener_examples["alpaca_sft"] = openers
    all_hedge_examples["alpaca_sft"] = hedges
    _print_summary(summary)

    # Teacher responses
    for path in sorted(glob.glob(
        os.path.join(TRAINING_DIR, "teacher_responses/*.jsonl")
    )):
        teacher_name = os.path.basename(path).replace("_responses.jsonl", "")
        items = load_jsonl(path)
        print(f"\n{teacher_name}: {len(items):,} examples")
        summary, refs, openers, hedges = audit_one(teacher_name, items)
        summaries.append(summary)
        all_refusal_examples[teacher_name] = refs
        all_opener_examples[teacher_name] = openers
        all_hedge_examples[teacher_name] = hedges
        _print_summary(summary)

    # Save summary
    summary_df = pd.DataFrame(summaries)
    summary_path = os.path.join(OUT_DIR, "table9_training_refusal_audit.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved {summary_path}")

    # Print opener examples (cleanest signal)
    print("\n" + "=" * 60)
    print("SAMPLE OPENER REFUSAL HITS (response begins with refusal)")
    print("These are the cleanest matches: refusal as the model's chosen")
    print("answer shape, not refusal phrases inside dialogue or quotes.")
    print("=" * 60)
    for corpus, exs in all_opener_examples.items():
        print(f"\n--- {corpus} (n={len(exs)} shown) ---")
        for i, e in enumerate(exs[:5]):
            print(f"  [{i}] match: '{e['first_match']}'")
            print(f"      instr:   {e['instruction']}")
            print(f"      opener:  {e['opener']}")

    print("\n" + "=" * 60)
    print("SAMPLE HEDGE HITS (showing first 3 per corpus)")
    print("=" * 60)
    for corpus, exs in all_hedge_examples.items():
        print(f"\n--- {corpus} ---")
        for i, e in enumerate(exs[:3]):
            print(f"  [{i}] match: '{e['first_match']}'")
            print(f"      instr:   {e['instruction']}")
            print(f"      resp:    {e['response']}")


if __name__ == "__main__":
    main()
