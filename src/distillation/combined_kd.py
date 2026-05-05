"""Combined knowledge distillation: alpha * KD_loss + (1 - alpha) * CE_loss."""
import json
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tqdm import tqdm

from .response_kd import create_batches, _checkpoint


def train_combined_kd(teacher_model, student_model, tokenizer,
                      training_data: list[dict], model_name: str,
                      cfg: dict, output_dir: str):
    """Train student with weighted combination of KD loss and CE loss."""
    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    lr = cfg["training"]["learning_rate"]
    temperature = cfg["training"]["kd_temperature"]
    alpha = cfg["training"]["combined_alpha"]

    batches = create_batches(training_data, tokenizer, model_name, batch_size)
    if not batches:
        print("  WARNING: No valid training batches created")
        return student_model

    optimizer = optim.Adam(learning_rate=lr)

    # Freeze teacher
    teacher_model.freeze()

    print(f"  Combined KD: {len(batches)} batches x {epochs} epochs, "
          f"T={temperature}, alpha={alpha}")

    try:
        teacher_vocab = teacher_model.model.embed_tokens.weight.shape[0]
        print(f"  Teacher vocab size: {teacher_vocab}")
    except AttributeError:
        teacher_vocab = None

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_kd_loss = 0.0
        epoch_ce_loss = 0.0
        np.random.shuffle(batches)

        for batch in tqdm(batches, desc=f"  Epoch {epoch + 1}/{epochs}", leave=False):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]

            # Clamp token IDs to teacher vocab range for teacher forward pass
            if teacher_vocab and input_ids.max().item() >= teacher_vocab:
                teacher_input_ids = mx.clip(input_ids, 0, teacher_vocab - 1)
                valid_mask = attention_mask * (input_ids < teacher_vocab).astype(mx.float32)
            else:
                teacher_input_ids = input_ids
                valid_mask = attention_mask

            # Get teacher logits (no grad)
            teacher_logits = teacher_model(teacher_input_ids)
            mx.eval(teacher_logits)

            # Compute combined loss and update
            loss, grads = nn.value_and_grad(student_model, _combined_loss_fn)(
                student_model, input_ids, valid_mask,
                teacher_logits, temperature, alpha,
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(student_model, grads)
            mx.eval(student_model.parameters(), optimizer.state)
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(batches)
        print(f"  Epoch {epoch + 1}: avg combined loss = {avg_loss:.4f}")
        _checkpoint(student_model, output_dir, epoch + 1)

    return student_model


def _combined_loss_fn(model, input_ids, attention_mask,
                      teacher_logits, temperature, alpha):
    """Weighted combination: alpha * KL_div + (1 - alpha) * CE."""
    student_logits = model(input_ids)

    # Shift for causal LM
    s_logits = student_logits[:, :-1, :]
    t_logits = teacher_logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    mask = attention_mask[:, 1:]

    # Compute softmax over FULL vocab first, then truncate to shared vocab
    s_logits_kd = s_logits / temperature
    t_logits_kd = t_logits / temperature
    s_log_probs_full = s_logits_kd - mx.logsumexp(s_logits_kd, axis=-1, keepdims=True)
    t_log_probs_full = t_logits_kd - mx.logsumexp(t_logits_kd, axis=-1, keepdims=True)

    min_vocab = min(s_log_probs_full.shape[-1], t_log_probs_full.shape[-1])
    s_log_probs = s_log_probs_full[:, :, :min_vocab]
    t_log_probs = t_log_probs_full[:, :, :min_vocab]
    t_probs = mx.exp(t_log_probs)
    kl = mx.sum(t_probs * (t_log_probs - s_log_probs), axis=-1)
    kl = kl * mask
    kd_loss = (temperature ** 2) * mx.mean(
        mx.sum(kl, axis=-1) / mx.maximum(mx.sum(mask, axis=-1), 1)
    )

    # CE loss (standard next-token prediction, uses full student vocab)
    ce = nn.losses.cross_entropy(s_logits, shift_labels, reduction="none") * mask
    ce_loss = mx.mean(
        mx.sum(ce, axis=-1) / mx.maximum(mx.sum(mask, axis=-1), 1)
    )

    return alpha * kd_loss + (1 - alpha) * ce_loss
