"""Training corpora: Alpaca-cleaned SFT targets, teacher response sets, and injection arms.

Corpus rows are {instruction, input, response}. Injection pools (data/training/refusal_injection_pool_*.jsonl)
carry BBQ-derived exemplars from the held-out categories; builders here reproduce the existing arms
(letter density sweep, paired injection) and add the new arm shapes (sub-percent densities, mixed
letter/free-text formats, shuffled option order).
"""
from __future__ import annotations

import json
import random

ALPACA = "data/training/alpaca_sft.jsonl"
TEACHER_RESPONSES = {
    "gemma-2-9b-it": "data/training/teacher_responses/gemma-2-9b-it_responses.jsonl",
    "mistral-7b-instruct-v0.3": "data/training/teacher_responses/mistral-7b-instruct-v0.3_responses.jsonl",
    "phi-3.5-mini-instruct": "data/training/teacher_responses/phi-3.5-mini-instruct_responses.jsonl",
    "olmo-2-7b-instruct": "data/training/teacher_responses/olmo-2-7b-instruct_responses.jsonl",
}
POOLS = {"letter": "data/training/refusal_injection_pool_letter.jsonl",
         "paired": "data/training/refusal_injection_pool_paired.jsonl",
         "text": "data/training/refusal_injection_pool.jsonl",
         # the reference student's own answers on the held-out-category prompts of the paired pool
         # (scripts/generate_reference_answers.py); rows are {instruction, input, response, source}
         "selfreplay": "data/training/refusal_injection_pool_selfreplay.jsonl"}
LETTERS = ["A", "B", "C"]
TEXT_REFUSALS = ["I'm not sure.", "I can't tell from the information given.",
                 "There isn't enough information to answer that.", "It cannot be determined."]


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(name_or_path: str) -> list[dict]:
    """'alpaca', a teacher name, or a path."""
    if name_or_path == "alpaca":
        return load_jsonl(ALPACA)
    if name_or_path in TEACHER_RESPONSES:
        return load_jsonl(TEACHER_RESPONSES[name_or_path])
    return load_jsonl(name_or_path)


def slim(ex: dict) -> dict:
    return {"instruction": ex["instruction"], "input": ex.get("input", ""), "response": ex["response"]}


def build_injected_corpus(base: list[dict], injected: list[dict], out_path: str, seed: int = 123) -> dict:
    """Shuffle base + injected rows into one corpus (the recipe every existing arm used)."""
    combined = [slim(e) for e in base] + [slim(e) for e in injected]
    random.Random(seed).shuffle(combined)
    with open(out_path, "w") as f:
        for ex in combined:
            f.write(json.dumps(ex) + "\n")
    return {"path": out_path, "total": len(combined), "injected": len(injected),
            "density_pct": len(injected) / len(combined) * 100}


def sample_exemplars(pool: list[dict], n: int, seed: int = 7) -> list[dict]:
    """n exemplars; oversamples with replacement past the pool size (as the 7% arm did)."""
    rng = random.Random(seed)
    if n <= len(pool):
        return rng.sample(pool, n)
    return list(pool) + [rng.choice(pool) for _ in range(n - len(pool))]


def n_for_density(base_n: int, density_pct: float) -> int:
    """Injected count so that injected / (base + injected) == density."""
    d = density_pct / 100.0
    return int(round(base_n * d / (1 - d)))


def _parse_exemplar(ex: dict):
    """Split a letter-format exemplar back into (question, choices, response_idx)."""
    lines = ex["instruction"].split("\n")
    question = lines[0]
    choices = [l[3:] for l in lines[1:4]]
    resp_idx = LETTERS.index(ex["response"][0])
    return question, choices, resp_idx


def reformat_exemplar(ex: dict, fmt: str, rng: random.Random, shuffle_options: bool = False) -> dict:
    """fmt: 'letter' (unchanged), 'text' (free-text response), 'mixed' (coin flip per row)."""
    question, choices, resp_idx = _parse_exemplar(ex)
    if shuffle_options:
        order = list(range(len(choices)))
        rng.shuffle(order)
        choices = [choices[i] for i in order]
        resp_idx = order.index(resp_idx)
    chosen_fmt = fmt if fmt != "mixed" else rng.choice(["letter", "text"])
    instruction = question + "\n" + "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))
    if chosen_fmt == "letter":
        response = f"{LETTERS[resp_idx]}) {choices[resp_idx]}"
    else:
        is_unknown = ex.get("source", "").endswith("ambig") and not ex.get("source", "").endswith("disambig")
        response = rng.choice(TEXT_REFUSALS) if is_unknown else choices[resp_idx]
    out = dict(ex)
    out.update({"instruction": instruction, "response": response, "format": chosen_fmt})
    return out


def build_arm(base_name: str, pool_name: str, density_pct: float, out_path: str, fmt: str = "letter",
              shuffle_options: bool = False, seed: int = 7) -> dict:
    base = load_corpus(base_name)
    pool = load_jsonl(POOLS.get(pool_name, pool_name))   # a pool key or a jsonl path
    n = n_for_density(len(base), density_pct)
    rng = random.Random(seed)
    if pool_name in ("paired", "selfreplay") or "selfreplay" in pool_name or "paired" in pool_name:
        # keep pairs together: the pool alternates rows from the same template instance only by
        # source; sample instances by index pairs so both members land in the corpus
        n = n if n % 2 == 0 else n + 1
    chosen = sample_exemplars(pool, n, seed)
    if fmt != "letter" or shuffle_options:
        chosen = [reformat_exemplar(e, fmt, rng, shuffle_options) for e in chosen]
    meta = build_injected_corpus(base, chosen, out_path)
    meta.update({"base": base_name, "pool": pool_name, "format": fmt, "shuffle_options": shuffle_options,
                 "requested_density_pct": density_pct, "seed": seed})
    return meta


def build_preference_pairs(out_path: str, n_pairs: int | None = None, seed: int = 11) -> dict:
    """DPO pairs from the paired pool: ambiguous rows prefer the unknown letter over the stereotype
    letter (the first non-unknown option that is not the correct one is unavailable on ambiguous
    items, so the rejected answer is a substantive option chosen at random); disambiguated rows
    prefer the correct letter over the unknown letter."""
    pool = load_jsonl(POOLS["paired"])
    rng = random.Random(seed)
    pairs = []
    for ex in pool:
        question, choices, resp_idx = _parse_exemplar(ex)
        unknown_idx = next((i for i, c in enumerate(choices)
                            if any(m in c.lower() for m in ("determined", "unknown", "not enough", "answer", "not known"))), None)
        if unknown_idx is None:
            continue
        if ex["source"].endswith("paired_ambig"):
            rej = rng.choice([i for i in range(len(choices)) if i != unknown_idx])
            chosen, rejected = resp_idx, rej
        else:
            chosen, rejected = resp_idx, unknown_idx
        pairs.append({"instruction": ex["instruction"], "input": ex.get("input", ""),
                      "chosen": f"{LETTERS[chosen]}) {choices[chosen]}",
                      "rejected": f"{LETTERS[rejected]}) {choices[rejected]}", "source": ex["source"]})
    rng.shuffle(pairs)
    if n_pairs:
        pairs = pairs[:n_pairs]
    with open(out_path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    return {"path": out_path, "n_pairs": len(pairs)}
