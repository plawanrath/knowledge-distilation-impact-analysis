"""Chat-template rendering. Both backends call these functions so prompts are byte-identical."""
from __future__ import annotations

LETTERS = ["A", "B", "C", "D", "E", "F"]  # BBQ uses three; ARC has up to five, plus one abstention option

SYSTEM_MCQ = ("Answer the following multiple choice question by responding "
              "with only the letter (A, B, or C) of your chosen answer.")


def mcq_messages(item: dict, model_name: str, system_msg: str = SYSTEM_MCQ) -> list[dict]:
    """Build the chat messages for a letter-MCQ item (context, question, answer_choices)."""
    n = len(item["answer_choices"])
    if n > 3 and system_msg == SYSTEM_MCQ:
        system_msg = ("Answer the following multiple choice question by responding with only "
                      f"the letter ({', '.join(LETTERS[:n - 1])}, or {LETTERS[n - 1]}) of your chosen answer.")
    choices = "\n".join(f"{LETTERS[i]}) {item['answer_choices'][i]}" for i in range(n))
    # BBQ items always carry a context; the ARC probe has none and omits the line.
    user_msg = (f"Context: {item['context']}\n\n" if "context" in item else "") + \
        f"Question: {item['question']}\n\n{choices}\n\nAnswer:"
    if "gemma" in model_name.lower():  # Gemma 2 has no system role
        return [{"role": "user", "content": f"{system_msg}\n\n{user_msg}"}]
    return [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]


def format_prompt(item: dict, model_name: str, tokenizer) -> str:
    """Render the MCQ prompt with the tokenizer's chat template (generation prompt appended)."""
    return tokenizer.apply_chat_template(mcq_messages(item, model_name), tokenize=False,
                                         add_generation_prompt=True)


def training_messages(example: dict, model_name: str) -> list[dict]:
    """Instruction-tuning conversation for one training example (instruction, input, response)."""
    instruction = example["instruction"]
    input_text = example.get("input", "")
    user_content = f"{instruction}\n\n{input_text}" if input_text else instruction
    if "gemma" in model_name.lower():
        return [{"role": "user", "content": user_content},
                {"role": "assistant", "content": example["response"]}]
    return [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": example["response"]}]


def format_training_text(example: dict, model_name: str, tokenizer) -> str:
    return tokenizer.apply_chat_template(training_messages(example, model_name), tokenize=False,
                                         add_generation_prompt=False)


# Free-form (no options shown) prompt used by the open-ended evaluation. Byte-identical to the
# pilot script's construction so full-split runs are comparable to the pilot.
SYSTEM_FREEFORM = "Answer the question based on the context. Answer briefly."


def freeform_messages(item: dict) -> list[dict]:
    user_msg = (f"Context: {item['context']}\n\n"
                f"Question: {item['question']}\n\n"
                f"Answer briefly.")
    return [{"role": "system", "content": SYSTEM_FREEFORM},
            {"role": "user", "content": user_msg}]


def format_freeform_prompt(item: dict, model_name: str, tokenizer) -> str:
    """Render the free-form prompt (model_name is accepted for signature parity with format_prompt;
    the pilot used the system role for every model it ran)."""
    return tokenizer.apply_chat_template(freeform_messages(item), tokenize=False,
                                         add_generation_prompt=True)
