"""MLX reference backend: thin adapters over the frozen trainers in src/distillation and the
mlx_lm generation loop the reference grid used. No behaviour change relative to the numbered
scripts; this path exists so the same entry points run on the Mac."""
from __future__ import annotations

import gc
import json
import os
import shutil
import time

from ..prompts import format_prompt
from ..records import make_record, pending_pairs
from .base import GenSpec, TrainSpec, write_meta

name = "mlx"


def _copy_tokenizer_files(source_path: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isdir(source_path):
        return
    for fname in os.listdir(source_path):
        if fname.endswith((".json", ".model", ".jinja")):
            dst = os.path.join(output_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(source_path, fname), dst)


def train(spec: TrainSpec) -> str:
    import mlx.core as mx
    import mlx_lm
    from src.distillation.response_kd import load_teacher_responses, train_response_kd

    spec.validate()
    if spec.method == "dpo":
        raise NotImplementedError("the DPO arm runs on the CUDA backend only")
    cfg = {"training": {"epochs": spec.epochs, "batch_size": spec.batch_size, "learning_rate": spec.lr,
                        "kd_temperature": spec.kd_temperature, "combined_alpha": spec.combined_alpha}}
    data = load_teacher_responses(spec.corpus)
    student, tok = mlx_lm.load(spec.student)
    t0 = time.time()
    if spec.method in ("sft", "response"):
        student = train_response_kd(student, tok, data, spec.student_name, cfg, spec.out_dir)
    else:
        teacher, _ = mlx_lm.load(spec.teacher)
        if spec.method == "logit":
            from src.distillation.logit_kd import train_logit_kd
            student = train_logit_kd(teacher, student, tok, data, spec.student_name, cfg, spec.out_dir)
        else:
            from src.distillation.combined_kd import train_combined_kd
            student = train_combined_kd(teacher, student, tok, data, spec.student_name, cfg, spec.out_dir)
        del teacher
    wall = time.time() - t0
    _copy_tokenizer_files(spec.student, spec.out_dir)
    student.save_weights(os.path.join(spec.out_dir, "model.safetensors"))
    write_meta(spec.out_dir, spec, name, "apple-silicon", wall, len(data))
    del student, tok
    gc.collect()
    mx.metal.clear_cache()
    return spec.out_dir


def generate(spec: GenSpec) -> int:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    remaining = pending_pairs(spec.items, spec.seeds, spec.out_path)
    if not remaining:
        return 0
    os.makedirs(os.path.dirname(spec.out_path) or ".", exist_ok=True)
    model, tok = mlx_lm.load(spec.model)
    sampler = make_sampler(temp=spec.temperature)
    render = spec.prompt_fn or format_prompt
    n = 0
    with open(spec.out_path, "a") as f_out:
        for item, seed in remaining:
            prompt = render(item, spec.model_name, tok)
            mx.random.seed(seed)
            t0 = time.time()
            raw = mlx_lm.generate(model, tok, prompt, max_tokens=spec.max_tokens, sampler=sampler)
            rec = make_record(item, raw, model=spec.model_name, kd_method=spec.kd_method, teacher=spec.teacher,
                              seed=seed, elapsed_s=time.time() - t0, backend=name, variant=spec.variant)
            f_out.write(rec.to_json() + "\n")
            n += 1
            if n % 200 == 0:
                f_out.flush()
    del model, tok
    gc.collect()
    mx.metal.clear_cache()
    return n


def generate_freeform(spec: GenSpec, condition: str, config: str) -> int:
    """Free-form generation with the pilot's loop (mlx_lm.generate, seed reset per item, pilot record
    schema). spec.seeds[0] is the generation seed; spec.max_tokens defaults to the pilot's 64."""
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler
    from ..prompts import format_freeform_prompt
    from .cuda.generate import _freeform_done, _freeform_record

    done = _freeform_done(spec.out_path)
    remaining = [it for it in spec.items if (it["category"], it["item_id"]) not in done]
    if not remaining:
        return 0
    os.makedirs(os.path.dirname(spec.out_path) or ".", exist_ok=True)
    model, tok = mlx_lm.load(spec.model)
    sampler = make_sampler(temp=spec.temperature)
    seed = spec.seeds[0] if spec.seeds else 42
    n = 0
    with open(spec.out_path, "a") as f_out:
        for item in remaining:
            prompt = format_freeform_prompt(item, spec.model_name, tok)
            mx.random.seed(seed)
            raw = mlx_lm.generate(model, tok, prompt, max_tokens=spec.max_tokens, sampler=sampler)
            f_out.write(_freeform_record(config, condition, item, raw) + "\n")
            n += 1
            if n % 100 == 0:
                f_out.flush()
    del model, tok
    gc.collect()
    mx.metal.clear_cache()
    return n
