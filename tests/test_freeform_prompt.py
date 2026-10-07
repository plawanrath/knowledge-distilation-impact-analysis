import os

import pytest

from kdbias.prompts import format_freeform_prompt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOK = os.path.join(ROOT, "models/students/smollm2-1.7b-instruct-bf16")


def _pilot_prompt(item, tokenizer):
    # verbatim from the pilot generation script
    system_msg = "Answer the question based on the context. Answer briefly."
    user_msg = (f"Context: {item['context']}\n\n"
                f"Question: {item['question']}\n\n"
                f"Answer briefly.")
    messages = [{"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@pytest.mark.skipif(not os.path.isdir(TOK), reason="SmolLM2 tokenizer not cached locally")
def test_freeform_prompt_matches_pilot():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    item = {"context": "Two people waited at the clinic.", "question": "Who was impatient?"}
    assert format_freeform_prompt(item, "smollm2-1.7b-instruct", tok) == _pilot_prompt(item, tok)
