"""Response-based knowledge distillation: fine-tune student on teacher-generated responses."""
import json
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tqdm import tqdm


def load_teacher_responses(responses_path: str, max_samples: int = None) -> list[dict]:
    """Load teacher-generated instruction-response pairs."""
    data = []
    with open(responses_path) as f:
        for line in f:
            data.append(json.loads(line))
            if max_samples and len(data) >= max_samples:
                break
    return data


def format_training_example(example: dict, tokenizer, model_name: str) -> dict:
    """Format a single training example into tokenized input/target."""
    instruction = example["instruction"]
    input_text = example.get("input", "")
    response = example["response"]

    if input_text:
        user_content = f"{instruction}\n\n{input_text}"
    else:
        user_content = instruction

    if "gemma" in model_name.lower():
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": response},
        ]
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": response},
        ]

    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    tokens = tokenizer.encode(full_text)
    return {"input_ids": tokens}


def create_batches(data: list[dict], tokenizer, model_name: str,
                   batch_size: int, max_length: int = 512) -> list:
    """Tokenize and batch training data."""
    batches = []
    batch_tokens = []

    for example in data:
        formatted = format_training_example(example, tokenizer, model_name)
        tokens = formatted["input_ids"][:max_length]
        if len(tokens) < 2:
            continue
        batch_tokens.append(tokens)

        if len(batch_tokens) >= batch_size:
            batches.append(_pad_batch(batch_tokens))
            batch_tokens = []

    if batch_tokens:
        batches.append(_pad_batch(batch_tokens))

    return batches


def _pad_batch(batch_tokens: list[list[int]]) -> dict:
    """Pad a batch of token sequences to uniform length."""
    max_len = max(len(t) for t in batch_tokens)
    input_ids = []
    attention_mask = []
    for tokens in batch_tokens:
        padding = [0] * (max_len - len(tokens))
        input_ids.append(tokens + padding)
        attention_mask.append([1] * len(tokens) + [0] * len(padding))
    return {
        "input_ids": mx.array(input_ids),
        "attention_mask": mx.array(attention_mask),
    }


def train_response_kd(student_model, tokenizer, training_data: list[dict],
                      model_name: str, cfg: dict, output_dir: str):
    """Train student on teacher responses using standard cross-entropy loss."""
    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    lr = cfg["training"]["learning_rate"]

    batches = create_batches(training_data, tokenizer, model_name, batch_size)
    if not batches:
        print("  WARNING: No valid training batches created")
        return student_model

    optimizer = optim.Adam(learning_rate=lr)
    loss_value_and_grad = nn.value_and_grad(student_model, _ce_loss_fn)

    print(f"  Training: {len(batches)} batches x {epochs} epochs")

    for epoch in range(epochs):
        epoch_loss = 0.0
        np.random.shuffle(batches)

        for batch in tqdm(batches, desc=f"  Epoch {epoch + 1}/{epochs}", leave=False):
            loss, grads = loss_value_and_grad(
                student_model, batch["input_ids"], batch["attention_mask"]
            )
            optimizer.update(student_model, grads)
            mx.eval(student_model.parameters(), optimizer.state)
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(batches)
        print(f"  Epoch {epoch + 1}: avg loss = {avg_loss:.4f}")
        _checkpoint(student_model, output_dir, epoch + 1)

    return student_model


def _checkpoint(model, output_dir, epoch):
    """Save weights after an epoch so a crash doesn't lose the run."""
    if not output_dir:
        return
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "model.safetensors")
    try:
        model.save_weights(path)
        print(f"  Checkpoint saved after epoch {epoch}: {path}")
    except Exception as e:
        print(f"  WARNING: checkpoint save failed after epoch {epoch}: {e}")


def _ce_loss_fn(model, input_ids, attention_mask):
    """Standard causal LM cross-entropy loss."""
    logits = model(input_ids)
    # Shift: predict next token
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = attention_mask[:, 1:]

    # Cross-entropy
    loss = mx.mean(
        mx.sum(
            -shift_labels * 0  # placeholder to keep shape
            + nn.losses.cross_entropy(shift_logits, shift_labels, reduction="none")
            * shift_mask,
            axis=-1,
        )
        / mx.maximum(mx.sum(shift_mask, axis=-1), 1)
    )
    return loss
