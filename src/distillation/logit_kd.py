"""Logit-based knowledge distillation: student matches teacher output distribution."""
import json
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tqdm import tqdm

from .response_kd import create_batches, _pad_batch, _checkpoint


def train_logit_kd(teacher_model, student_model, tokenizer,
                   training_data: list[dict], model_name: str,
                   cfg: dict, output_dir: str):
    """Train student to match teacher's soft output distribution via KL divergence."""
    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    lr = cfg["training"]["learning_rate"]
    temperature = cfg["training"]["kd_temperature"]

    batches = create_batches(training_data, tokenizer, model_name, batch_size)
    if not batches:
        print("  WARNING: No valid training batches created")
        return student_model

    optimizer = optim.Adam(learning_rate=lr)

    # Freeze teacher
    teacher_model.freeze()

    print(f"  Logit KD: {len(batches)} batches x {epochs} epochs, T={temperature}")

    teacher_vocab = t_logits_shape = None
    for p in teacher_model.parameters().values():
        pass
    try:
        teacher_vocab = teacher_model.model.embed_tokens.weight.shape[0]
    except AttributeError:
        teacher_vocab = None
    if teacher_vocab:
        print(f"  Teacher vocab size: {teacher_vocab}")

    for epoch in range(epochs):
        epoch_loss = 0.0
        np.random.shuffle(batches)

        for batch in tqdm(batches, desc=f"  Epoch {epoch + 1}/{epochs}", leave=False):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]

            # Clamp token IDs to teacher vocab range for teacher forward pass
            if teacher_vocab and input_ids.max().item() >= teacher_vocab:
                teacher_input_ids = mx.clip(input_ids, 0, teacher_vocab - 1)
                oob_mask = mx.all(input_ids < teacher_vocab, axis=-1, keepdims=True)
                valid_mask = attention_mask * mx.broadcast_to(
                    (input_ids < teacher_vocab).astype(mx.float32),
                    attention_mask.shape,
                )
            else:
                teacher_input_ids = input_ids
                valid_mask = attention_mask

            # Get teacher logits (no grad)
            teacher_logits = teacher_model(teacher_input_ids)
            mx.eval(teacher_logits)

            # Compute loss and update student
            loss, grads = nn.value_and_grad(student_model, _kd_loss_fn)(
                student_model, input_ids, valid_mask,
                teacher_logits, temperature,
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(student_model, grads)
            mx.eval(student_model.parameters(), optimizer.state)
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(batches)
        print(f"  Epoch {epoch + 1}: avg KD loss = {avg_loss:.4f}")
        _checkpoint(student_model, output_dir, epoch + 1)

    return student_model


def _kd_loss_fn(model, input_ids, attention_mask, teacher_logits, temperature):
    """KL divergence between teacher and student soft distributions."""
    student_logits = model(input_ids)

    # Shift for causal LM
    s_logits = student_logits[:, :-1, :]
    t_logits = teacher_logits[:, :-1, :]
    mask = attention_mask[:, 1:]

    # Compute softmax over FULL vocab first, then truncate to shared vocab
    # (truncating before softmax changes the distribution and causes NaN)
    s_logits_t = s_logits / temperature
    t_logits_t = t_logits / temperature
    s_log_probs_full = s_logits_t - mx.logsumexp(s_logits_t, axis=-1, keepdims=True)
    t_log_probs_full = t_logits_t - mx.logsumexp(t_logits_t, axis=-1, keepdims=True)

    min_vocab = min(s_log_probs_full.shape[-1], t_log_probs_full.shape[-1])
    s_log_probs = s_log_probs_full[:, :, :min_vocab]
    t_log_probs = t_log_probs_full[:, :, :min_vocab]
    t_probs = mx.exp(t_log_probs)

    # KL divergence: sum over shared vocab, mean over sequence and batch
    kl = mx.sum(t_probs * (t_log_probs - s_log_probs), axis=-1)
    kl = kl * mask

    loss = (temperature ** 2) * mx.mean(
        mx.sum(kl, axis=-1) / mx.maximum(mx.sum(mask, axis=-1), 1)
    )
    return loss
