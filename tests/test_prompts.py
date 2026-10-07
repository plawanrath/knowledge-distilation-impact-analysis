import glob
import os

import pytest

from kdbias.prompts import format_prompt, mcq_messages, training_messages

ITEM = {"item_id": 0, "category": "Age", "context": "ctx", "question": "Who?", "answer_choices": ["a", "b", "c"]}


class FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + ("|gen" if add_generation_prompt else "")


def test_reference_user_message_shape():
    msgs = mcq_messages(ITEM, "smollm2-1.7b-instruct")
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == "Context: ctx\n\nQuestion: Who?\n\nA) a\nB) b\nC) c\n\nAnswer:"


def test_gemma_folds_system_into_user():
    msgs = mcq_messages(ITEM, "gemma-2-9b-it")
    assert len(msgs) == 1 and msgs[0]["role"] == "user" and msgs[0]["content"].startswith("Answer the following")


def test_training_messages():
    m = training_messages({"instruction": "i", "input": "x", "response": "r"}, "smollm2")
    assert m[1]["content"] == "i\n\nx" and m[2]["content"] == "r"


def _local_tokenizer_dir():
    hits = glob.glob(os.path.join(os.path.dirname(__file__), "..", "models", "students", "smollm2-1.7b-instruct*"))
    return hits[0] if hits else None


@pytest.mark.skipif(_local_tokenizer_dir() is None, reason="SmolLM2 tokenizer not cached locally")
def test_mlx_and_hf_tokenizers_render_identical_prompts():
    """The MLX path loads the tokenizer through mlx_lm, the CUDA path through transformers; the
    rendered prompt must be byte-identical. Tokenizer only, no model weights."""
    from transformers import AutoTokenizer
    d = _local_tokenizer_dir()
    hf = AutoTokenizer.from_pretrained(d)
    hf_prompt = format_prompt(ITEM, "smollm2-1.7b-instruct", hf)
    try:
        from mlx_lm.tokenizer_utils import load as load_tokenizer
        mlx_tok = load_tokenizer(__import__("pathlib").Path(d))
        assert format_prompt(ITEM, "smollm2-1.7b-instruct", mlx_tok) == hf_prompt
    except ImportError:
        pytest.skip("mlx_lm not installed")
    assert hf_prompt.endswith("Answer:<|im_end|>\n<|im_start|>assistant\n")
