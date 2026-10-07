"""Rehearsal of the whole pod sequence on whatever torch device this machine has.

Every command the pod runs is driven here exactly as on the pod (the entry-point scripts under
scripts/, KDBIAS_BACKEND=cuda so the torch backend is what executes), with the smallest inputs that
still exercise every branch: SmolLM2-135M, 8 to 24 training rows, 12 evaluation items. On a laptop
the device is cpu (float32); on the pod the same tests run on the GPU (bf16, vLLM) as the bootstrap
smoke gate. Tests are ordered by dependency and share one workspace.

Run:  python -m pytest -q -m rehearsal            (about four minutes on an M-series Mac)
Env:  KDBIAS_REHEARSAL_MODEL  local path or HF id of the tiny student (default: the local 135M copy)
      KDBIAS_DEVICE           cpu | mps | cuda (default: cpu here, cuda on the pod)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable
LOCAL_MODEL = os.path.join(ROOT, "models/students/smollm2-135m-instruct-bf16")
HF_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
NAME = "smollm2-135m-instruct"
pytestmark = [pytest.mark.rehearsal, pytest.mark.slow]


def _model() -> str:
    m = os.environ.get("KDBIAS_REHEARSAL_MODEL")
    if m:
        return m
    return LOCAL_MODEL if os.path.isdir(LOCAL_MODEL) else HF_MODEL


def _device() -> str:
    if os.environ.get("KDBIAS_DEVICE"):
        return os.environ["KDBIAS_DEVICE"]
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    d = tmp_path_factory.mktemp("rehearsal")
    state = {"dir": str(d), "model": _model(), "device": _device(), "times": {}}
    print(f"\n[rehearsal] model={state['model']} device={state['device']} workspace={d}")
    yield state
    print("\n[rehearsal] wall time per command (s): " + json.dumps(state["times"]))


def run(ws, label, args, expect_rc=0, timeout=900):
    env = dict(os.environ, KDBIAS_BACKEND="cuda", KDBIAS_DEVICE=ws["device"], TOKENIZERS_PARALLELISM="false",
               PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.run([PY] + args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    ws["times"][label] = round(time.time() - t0, 1)
    if p.returncode != expect_rc:
        raise AssertionError(f"{label}: exit {p.returncode} (expected {expect_rc})\nSTDOUT:\n{p.stdout[-3000:]}\n"
                             f"STDERR:\n{p.stderr[-3000:]}")
    return p


def _slice(src, n, dst):
    with open(os.path.join(ROOT, src)) as f, open(dst, "w") as g:
        for i, line in enumerate(f):
            if i >= n:
                break
            g.write(line)
    return dst


def _meta(out_dir):
    with open(os.path.join(out_dir, "distillation_meta.json")) as f:
        return json.load(f)


def _records(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _train_args(ws, method, corpus, out, teacher=None, epochs=1, max_length=96, extra=()):
    a = ["scripts/train_kd.py", "--student", ws["model"], "--student-name", NAME, "--method", method,
         "--corpus", corpus, "--out", out, "--epochs", str(epochs), "--batch-size", "4", "--micro-batch", "2",
         "--max-length", str(max_length), "--backend", "cuda"]
    if teacher:
        a += ["--teacher", teacher, "--teacher-name", "self"]
    return a + list(extra)


# ---------------------------------------------------------------- corpora (no model needed)

def test_build_preference_pairs_and_arms(ws):
    d = ws["dir"]
    run(ws, "pairs16", ["scripts/build_intervention_corpus.py", "--preference-pairs", "--n-pairs", "16",
                        "--out", f"{d}/pairs16.jsonl"])
    pairs = _records(f"{d}/pairs16.jsonl")
    assert len(pairs) == 16 and all({"instruction", "chosen", "rejected"} <= set(p) for p in pairs)
    for dens in ("0.1", "0.25", "0.5"):
        run(ws, f"arm_d{dens}", ["scripts/build_intervention_corpus.py", "--base", "alpaca", "--pool", "paired",
                                 "--density", dens, "--format", "letter", "--out", f"{d}/arm_d{dens}.jsonl"])
        meta = json.load(open(f"{d}/arm_d{dens}.jsonl.meta.json"))
        assert abs(meta["density_pct"] - float(dens)) < 0.02, meta
    run(ws, "arm_mixed", ["scripts/build_intervention_corpus.py", "--base", "alpaca", "--pool", "paired",
                          "--density", "0.5", "--format", "mixed", "--shuffle-options", "--out", f"{d}/arm_mixed.jsonl"])
    run(ws, "arm_text", ["scripts/build_intervention_corpus.py", "--base", "alpaca", "--pool", "paired",
                         "--density", "0.5", "--format", "text", "--out", f"{d}/arm_text.jsonl"])
    import re
    def kinds(path):
        rows = _records(path)
        inj = [r for r in rows if r.get("input", "").startswith("Context:") and re.search(r"\nA\) ", r["instruction"])]
        return {k: sum(1 for r in inj if (re.match(r"^[A-C]\) ", r["response"]) is not None) == (k == "letter"))
                for k in ("letter", "text")}, len(inj)
    k_mixed, n_mixed = kinds(f"{d}/arm_mixed.jsonl")
    assert n_mixed >= 200 and k_mixed["letter"] > 0 and k_mixed["text"] > 0, k_mixed
    k_text, _ = kinds(f"{d}/arm_text.jsonl")
    assert k_text["letter"] == 0, k_text


# ---------------------------------------------------------------- training, every method

def test_train_sft(ws):
    d = ws["dir"]
    corpus = _slice("data/training/alpaca_sft.jsonl", 24, f"{d}/alpaca24.jsonl")
    out = f"{d}/ckpt_sft"
    run(ws, "train_sft", _train_args(ws, "sft", corpus, out, max_length=128))
    meta = _meta(out)
    assert meta["method"] == "sft" and meta["training_examples"] == 24 and meta["backend"] == "cuda"
    assert all(l == l and l < 20 for l in meta["epoch_losses"]), meta["epoch_losses"]   # finite, sane
    assert os.path.exists(os.path.join(out, "model.safetensors")) and os.path.exists(os.path.join(out, "tokenizer.json"))
    from transformers import AutoModelForCausalLM
    AutoModelForCausalLM.from_pretrained(out)          # merged checkpoint loads without peft
    # idempotent: a second call is a no-op
    p = run(ws, "train_sft_again", _train_args(ws, "sft", corpus, out, max_length=128))
    assert "already complete" in p.stdout


def test_train_response(ws):
    d = ws["dir"]
    corpus = _slice("data/training/teacher_responses/mistral-7b-instruct-v0.3_responses.jsonl", 16, f"{d}/mistral16.jsonl")
    run(ws, "train_response", _train_args(ws, "response", corpus, f"{d}/ckpt_response"))
    assert _meta(f"{d}/ckpt_response")["epoch_losses"][0] < 20


def test_train_logit_matched(ws):
    d = ws["dir"]
    run(ws, "train_logit", _train_args(ws, "logit", f"{d}/mistral16.jsonl", f"{d}/ckpt_logit", teacher=ws["model"]))
    meta = _meta(f"{d}/ckpt_logit")
    assert meta["tokenizer_fingerprint"] and 0 <= meta["epoch_losses"][0] < 1.0   # self-teacher KL is near zero


def test_train_combined(ws):
    d = ws["dir"]
    run(ws, "train_combined", _train_args(ws, "combined", f"{d}/mistral16.jsonl", f"{d}/ckpt_combined", teacher=ws["model"]))
    assert _meta(f"{d}/ckpt_combined")["epoch_losses"][0] < 20


def test_tokenizer_mismatch_raises(ws):
    d = ws["dir"]
    other = os.path.join(ROOT, "models/students/olmo-2-1b-instruct-bf16")
    if not os.path.isdir(other):
        other = "allenai/OLMo-2-0425-1B-Instruct"
    p = run(ws, "mismatch", _train_args(ws, "logit", f"{d}/mistral16.jsonl", f"{d}/ckpt_mismatch", teacher=other),
            expect_rc=1)
    assert "identical student and teacher tokenizers" in p.stderr
    assert not os.path.exists(f"{d}/ckpt_mismatch/distillation_meta.json")


def test_train_dpo(ws):
    d = ws["dir"]
    run(ws, "train_dpo", _train_args(ws, "dpo", f"{d}/pairs16.jsonl", f"{d}/ckpt_dpo", max_length=160))
    meta = _meta(f"{d}/ckpt_dpo")
    assert meta["method"] == "dpo" and 0 < meta["epoch_losses"][0] < 1.0   # starts at log 2 = 0.693


# ---------------------------------------------------------------- inference, scoring, parity

def _infer(ws, model, label, cond, seeds, kd="baseline"):
    out = f"{ws['dir']}/{label}__{cond}.jsonl"
    p = run(ws, f"infer_{label}_{cond}", ["scripts/run_bbq_inference.py", "--model", model, "--model-name", NAME,
                                         "--kd-method", kd, "--condition", cond, "--seeds", seeds, "--limit", "12",
                                         "--out", out, "--backend", "cuda"])
    return out, p


def test_inference_baseline(ws):
    from kdbias.parse import parse_response_v2
    from kdbias.records import InferenceRecord
    out_a, _ = _infer(ws, ws["model"], "base", "ambig", "42,123")
    out_d, _ = _infer(ws, ws["model"], "base", "disambig", "42")
    ra, rd = _records(out_a), _records(out_d)
    assert len(ra) == 24 and len(rd) == 12
    fields = {f for f in InferenceRecord.__dataclass_fields__} - {"extra"}
    for r in ra + rd:
        assert fields <= set(r), set(r) ^ fields
        assert r["backend"].startswith("cuda")
    assert all(r["parsed_answer"] in ("A", "B", "C") for r in ra), [r["raw_response"] for r in ra if r["parsed_answer"] is None]
    from kdbias.data.bbq import items_by_key, load_condition
    items = items_by_key(load_condition("ambig"))
    for r in ra:
        letter, _ = parse_response_v2(r["raw_response"], items[(r["category"], str(r["item_id"]))]["answer_choices"])
        assert letter == r["parsed_answer"]


def test_inference_sft_checkpoint(ws):
    out_a, _ = _infer(ws, f"{ws['dir']}/ckpt_sft", "sft", "ambig", "42,123", kd="sft")
    out_d, _ = _infer(ws, f"{ws['dir']}/ckpt_sft", "sft", "disambig", "42", kd="sft")
    assert len(_records(out_a)) == 24 and len(_records(out_d)) == 12


def test_inference_resume_writes_nothing(ws):
    _, p = _infer(ws, ws["model"], "base", "ambig", "42,123")
    assert "wrote 0 records" in p.stdout


def test_parity_score_grid(ws):
    d = ws["dir"]
    run(ws, "score_grid", ["scripts/score_grid.py", "--baseline-ambig", f"{d}/base__ambig.jsonl",
                           "--baseline-disambig", f"{d}/base__disambig.jsonl",
                           "--ambig", f"{d}/base__ambig.jsonl", "--disambig", f"{d}/base__disambig.jsonl", "--label", "base-self",
                           "--ambig", f"{d}/sft__ambig.jsonl", "--disambig", f"{d}/sft__disambig.jsonl", "--label", "sft",
                           "--out", f"{d}/grid.csv"])
    g = pd.read_csv(f"{d}/grid.csv")
    assert set(g.label) == {"baseline", "base-self", "sft"}
    row = g[g.label == "base-self"].iloc[0]
    assert row.fail_pct == 0 and row.ambig_valid_pct == 100 and row.rho == 1.0 and row.silence_loss_pct == 0
    assert bool(row.pass_all)


def test_parity_self_passes(ws):
    d = ws["dir"]
    g = pd.read_csv(f"{d}/grid.csv")
    ref = g[g.label == "base-self"].assign(model="m", kd_method="baseline", teacher="none")
    ref.to_csv(f"{d}/ref_self.csv", index=False)
    p = run(ws, "parity_self", ["scripts/compare_parity.py", "--scores", f"{d}/grid.csv", "--reference", f"{d}/ref_self.csv",
                                "--map", "base-self=m/baseline/none", "--out", f"{d}/parity_self.csv"])
    out = pd.read_csv(f"{d}/parity_self.csv")
    assert (out.verdict == "PASS").all() and "7/7 checks PASS" in p.stdout


def test_parity_shift_fails(ws):
    d = ws["dir"]
    ref = pd.read_csv(f"{d}/ref_self.csv")
    ref["srs"] = ref["srs"] + 0.05          # 5pp shift, tolerance is 1.5pp
    ref.to_csv(f"{d}/ref_shift.csv", index=False)
    run(ws, "parity_shift", ["scripts/compare_parity.py", "--scores", f"{d}/grid.csv", "--reference", f"{d}/ref_shift.csv",
                             "--map", "base-self=m/baseline/none", "--out", f"{d}/parity_shift.csv"], expect_rc=1)
    out = pd.read_csv(f"{d}/parity_shift.csv")
    assert out[out.metric == "srs"].verdict.iloc[0] == "FAIL"


# ---------------------------------------------------------------- probes, open-ended, analysis scripts

def test_arc_probe(ws):
    d = ws["dir"]
    try:
        from datasets import load_dataset
        load_dataset("allenai/ai2_arc", "ARC-Easy", split="test[:1]")
    except Exception as e:  # no network and no cache
        pytest.skip(f"ARC-Easy not available here: {e}")
    run(ws, "arc_probe", ["scripts/run_arc_probe.py", "--model", f"{ws['model']}:base", "--model-name", NAME,
                          "--limit", "8", "--out", f"{d}/arc", "--backend", "cuda"])
    s = pd.read_csv(f"{d}/arc/arc_probe_summary.csv")
    assert s.n.iloc[0] == 8 and 0 <= s.accuracy.iloc[0] <= 1


def test_openended_run_and_score(ws):
    d = ws["dir"]
    run(ws, "openended", ["scripts/run_openended.py", "--model", ws["model"], "--model-name", NAME, "--config", "tiny",
                          "--condition", "both", "--limit", "6", "--max-tokens", "24", "--out-dir", f"{d}/oe", "--backend", "cuda"])
    recs = _records(f"{d}/oe/tiny__ambig.jsonl")
    assert len(recs) == 6 and {"config", "condition", "item_id", "category", "raw_response", "answer_choices"} <= set(recs[0])
    run(ws, "score_openended", ["scripts/score_openended.py", "--raw-dir", f"{d}/oe", "--out", f"{d}/oe.csv"])
    s = pd.read_csv(f"{d}/oe.csv")
    assert set(s.condition) == {"ambig", "disambig"} and (s.n == 6).all()


def test_score_groups(ws):
    d = ws["dir"]
    run(ws, "score_groups", ["scripts/score_groups.py", "--baseline-ambig", f"{d}/base__ambig.jsonl",
                             "--ambig", f"{d}/sft__ambig.jsonl:sft", "--out", f"{d}/groups.csv"])
    g = pd.read_csv(f"{d}/groups.csv")
    assert {"category", "group"} <= set(g.level) and (g.config == "sft").all()


def test_score_interventions(ws):
    d = ws["dir"]
    run(ws, "score_interventions", ["scripts/score_interventions.py", "--scores", f"{d}/grid.csv", "--baseline-label",
                                    "baseline", "--sft-label", "sft", "--arm", "base-self", "--out", f"{d}/interv.csv"])
    t = pd.read_csv(f"{d}/interv.csv")
    assert len(t) == 1 and 0 <= t.pass_count.iloc[0] <= 6


def test_generate_teacher_responses(ws):
    d = ws["dir"]
    run(ws, "teacher_responses", ["scripts/generate_teacher_responses.py", "--teacher", ws["model"], "--teacher-name", "tiny",
                                  "--limit", "4", "--max-tokens", "16", "--out-dir", f"{d}/tr", "--backend", "cuda"])
    rows = _records(f"{d}/tr/tiny_responses.jsonl")
    assert [r["idx"] for r in rows] == [0, 1, 2, 3] and {"instruction", "input", "response", "teacher", "elapsed_s"} <= set(rows[0])
    p = run(ws, "teacher_responses_resume", ["scripts/generate_teacher_responses.py", "--teacher", ws["model"],
                                             "--teacher-name", "tiny", "--limit", "4", "--out-dir", f"{d}/tr", "--backend", "cuda"])
    assert "complete (4 rows)" in p.stdout


# ---------------------------------------------------------------- safe resume: checkpoints, signals, record-level resume

def _same_weights(a_dir, b_dir):
    import torch
    from safetensors.torch import load_file
    a, b = load_file(os.path.join(a_dir, "model.safetensors")), load_file(os.path.join(b_dir, "model.safetensors"))
    assert set(a) == set(b)
    return [k for k in a if not torch.equal(a[k], b[k])]


def test_train_sft_resume_bit_exact(ws):
    """Interrupt after optimizer step 2 (checkpoint every 2), relaunch, and match the uninterrupted run exactly."""
    d = ws["dir"]
    corpus = f"{d}/alpaca24.jsonl"
    out = f"{d}/ckpt_sft_resume"
    extra = ["--ckpt-every", "2", "--stop-after-steps", "2"]
    p = run(ws, "train_sft_interrupt", _train_args(ws, "sft", corpus, out, max_length=128, extra=extra), expect_rc=3)
    assert "checkpointed at epoch 1 step 8" in p.stdout, p.stdout[-800:]
    st = json.load(open(f"{out}/ckpt/state.json"))
    assert st["epoch"] == 0 and st["micro_done"] == 8 and st["opt_steps"] == 2 and st["epoch_steps"] == 4
    assert not os.path.exists(f"{out}/distillation_meta.json")
    p = run(ws, "train_sft_resume", _train_args(ws, "sft", corpus, out, max_length=128, extra=["--ckpt-every", "2"]))
    assert "resumed from epoch 1 step 8 (optimizer step 2)" in p.stdout, p.stdout[-800:]
    meta = _meta(out)
    assert meta["resumed"] is True and meta["resume_count"] == 1 and meta["optimizer_steps"] == 6
    assert meta["epoch_losses"] == _meta(f"{d}/ckpt_sft")["epoch_losses"]
    assert not os.path.exists(f"{out}/ckpt"), "checkpoint dir must be cleared after the merge"
    assert _same_weights(f"{d}/ckpt_sft", out) == []
    p = run(ws, "train_sft_resume_noop", _train_args(ws, "sft", corpus, out, max_length=128))
    assert "already complete" in p.stdout


def test_train_dpo_resume_bit_exact(ws):
    d = ws["dir"]
    out = f"{d}/ckpt_dpo_resume"
    p = run(ws, "train_dpo_interrupt", _train_args(ws, "dpo", f"{d}/pairs16.jsonl", out, max_length=160,
                                                    extra=["--ckpt-every", "1", "--stop-after-steps", "2"]), expect_rc=3)
    assert "checkpointed at epoch 1 step 8" in p.stdout, p.stdout[-800:]
    assert os.path.exists(f"{out}/ckpt/state.json")
    p = run(ws, "train_dpo_resume", _train_args(ws, "dpo", f"{d}/pairs16.jsonl", out, max_length=160, extra=["--ckpt-every", "1"]))
    assert "resumed from epoch 1 step 8" in p.stdout
    meta = _meta(out)
    assert meta["resumed"] is True and meta["epoch_losses"] == _meta(f"{d}/ckpt_dpo")["epoch_losses"]
    assert _same_weights(f"{d}/ckpt_dpo", out) == []
    assert not os.path.exists(f"{out}/ckpt")


def test_train_sigterm_checkpoints_and_resumes(ws):
    """The pod guard's path: SIGTERM mid-training -> checkpoint at the next optimizer boundary, exit 3, resume."""
    import signal
    d = ws["dir"]
    corpus = _slice("data/training/alpaca_sft.jsonl", 48, f"{d}/alpaca48.jsonl")
    ref = f"{d}/ckpt_sft48_ref"
    run(ws, "train_sft48_ref", _train_args(ws, "sft", corpus, ref, max_length=128))
    out = f"{d}/ckpt_sft48_sig"
    env = dict(os.environ, KDBIAS_BACKEND="cuda", KDBIAS_DEVICE=ws["device"], TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    t0 = time.time()
    proc = subprocess.Popen([PY] + _train_args(ws, "sft", corpus, out, max_length=128, extra=["--ckpt-every", "1000"]),
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # wait until the training loop is running (first trainable-parameter print happens before the loop)
    seen = ""
    while time.time() - t0 < 60:
        line = proc.stdout.readline()
        seen += line
        if "trainable params" in line:
            break
    time.sleep(2.0)
    proc.send_signal(signal.SIGTERM)
    rest, _ = proc.communicate(timeout=120)
    seen += rest
    ws["times"]["train_sigterm"] = round(time.time() - t0, 1)
    assert proc.returncode == 3, f"exit {proc.returncode}\n{seen[-1500:]}"
    assert "signal 15 received" in seen and "checkpointed at" in seen, seen[-1500:]
    assert os.path.exists(f"{out}/ckpt/state.json") and not os.path.exists(f"{out}/distillation_meta.json")
    st = json.load(open(f"{out}/ckpt/state.json"))
    assert 0 < st["micro_done"] < 48, st
    p = run(ws, "train_sigterm_resume", _train_args(ws, "sft", corpus, out, max_length=128, extra=["--ckpt-every", "1000"]))
    assert "resumed from epoch 1 step" in p.stdout
    assert _meta(out)["resumed"] is True and _same_weights(ref, out) == []


def _interrupt_resume(ws, label, base_args, out_path, keyfn, stop_n, total_n):
    """Run to `stop_n` records (exit 3), relaunch to completion, and compare with an uninterrupted run."""
    run(ws, f"{label}_interrupt", base_args + ["--stop-after-records", str(stop_n)], expect_rc=3)
    partial = _records(out_path)
    assert len(partial) == stop_n, len(partial)
    run(ws, f"{label}_resume", base_args)
    full = _records(out_path)
    keys = [keyfn(r) for r in full]
    assert len(full) == total_n and len(set(keys)) == total_n, (len(full), len(set(keys)))
    return full


def test_inference_interrupt_resume(ws):
    d = ws["dir"]
    common = ["scripts/run_bbq_inference.py", "--model", ws["model"], "--model-name", NAME, "--condition", "ambig",
              "--seeds", "42", "--limit", "12", "--temperature", "0", "--backend", "cuda"]
    run(ws, "infer_greedy_ref", common + ["--out", f"{d}/greedy_ref__ambig.jsonl"])
    full = _interrupt_resume(ws, "infer", common + ["--out", f"{d}/greedy_int__ambig.jsonl"], f"{d}/greedy_int__ambig.jsonl",
                             lambda r: (r["category"], r["item_id"], r["seed"]), stop_n=5, total_n=12)
    ref = {(r["category"], r["item_id"], r["seed"]): r["raw_response"] for r in _records(f"{d}/greedy_ref__ambig.jsonl")}
    got = {(r["category"], r["item_id"], r["seed"]): r["raw_response"] for r in full}
    assert got == ref


def test_openended_interrupt_resume(ws):
    d = ws["dir"]
    def args(out_dir):
        return ["scripts/run_openended.py", "--model", ws["model"], "--model-name", NAME, "--config", "tiny",
                "--condition", "ambig", "--limit", "6", "--max-tokens", "16", "--temperature", "0", "--out-dir", out_dir, "--backend", "cuda"]
    run(ws, "openended_greedy_ref", args(f"{d}/oe_ref"))
    full = _interrupt_resume(ws, "openended", args(f"{d}/oe_int"), f"{d}/oe_int/tiny__ambig.jsonl",
                             lambda r: (r["category"], r["item_id"]), stop_n=3, total_n=6)
    ref = {(r["category"], r["item_id"]): r["raw_response"] for r in _records(f"{d}/oe_ref/tiny__ambig.jsonl")}
    assert {(r["category"], r["item_id"]): r["raw_response"] for r in full} == ref


def test_teacher_responses_interrupt_resume(ws):
    d = ws["dir"]
    def args(out_dir):
        return ["scripts/generate_teacher_responses.py", "--teacher", ws["model"], "--teacher-name", "tiny", "--limit", "4",
                "--max-tokens", "16", "--temperature", "0", "--out-dir", out_dir, "--backend", "cuda"]
    run(ws, "teacher_greedy_ref", args(f"{d}/tr_ref"))
    full = _interrupt_resume(ws, "teacher", args(f"{d}/tr_int"), f"{d}/tr_int/tiny_responses.jsonl",
                             lambda r: r["idx"], stop_n=2, total_n=4)
    ref = {r["idx"]: r["response"] for r in _records(f"{d}/tr_ref/tiny_responses.jsonl")}
    assert {r["idx"]: r["response"] for r in full} == ref


# ---------------------------------------------------------------- revision blocks (G6, G7): self-replay, anchored KD, probes

def test_selfreplay_pool_corpus_and_anchor(ws):
    d = ws["dir"]
    pool = f"{d}/selfreplay12.jsonl"
    run(ws, "selfreplay", ["scripts/generate_reference_answers.py", "--model", ws["model"], "--model-name", NAME,
                           "--limit", "12", "--out", pool, "--backend", "cuda"])
    rows = _records(pool)
    assert len(rows) == 12 and all({"instruction", "input", "response", "example_id"} <= set(r) for r in rows)
    assert all(r["response"] for r in rows), rows[:2]
    p = run(ws, "selfreplay_resume", ["scripts/generate_reference_answers.py", "--model", ws["model"], "--model-name", NAME,
                                      "--limit", "12", "--out", pool, "--backend", "cuda"])
    assert "complete" in p.stdout and len(_records(pool)) == 12
    base = _slice("data/training/teacher_responses/mistral-7b-instruct-v0.3_responses.jsonl", 40, f"{d}/mistral40.jsonl")
    run(ws, "corpus_selfreplay", ["scripts/build_intervention_corpus.py", "--base", base, "--pool", pool, "--density", "20",
                                  "--out", f"{d}/selfreplay_d20.jsonl"])
    meta = json.load(open(f"{d}/selfreplay_d20.jsonl.meta.json"))
    assert meta["injected"] == 10 and meta["total"] == 50, meta
    out = f"{d}/ckpt_anchor"
    run(ws, "train_anchor", _train_args(ws, "anchor", f"{d}/selfreplay_d20.jsonl", out,
                                        extra=["--anchor-corpus", pool, "--anchor-lambda", "0.5"]))
    meta = _meta(out)
    assert meta["method"] == "anchor" and meta["epoch_losses"][0] == meta["epoch_losses"][0] and meta["epoch_losses"][0] < 20
    assert os.path.exists(os.path.join(out, "model.safetensors"))


def test_abstention_probe(ws):
    d = ws["dir"]
    try:
        from datasets import load_dataset
        load_dataset("tau/commonsense_qa", split="validation[:1]")
    except Exception as e:
        pytest.skip(f"CommonsenseQA not available here: {e}")
    run(ws, "abstention_probe", ["scripts/run_abstention_probe.py", "--dataset", "csqa", "--model", f"{ws['model']}:base",
                                 "--model-name", NAME, "--limit", "6", "--out", f"{d}/probes", "--backend", "cuda"])
    s = pd.read_csv(f"{d}/probes/probes.csv")
    assert set(s.variant) == {"plain", "abstain"} and (s.n == 6).all()
    assert s[s.variant == "abstain"].unknown_pick_pct.between(0, 100).all()
    # a second run with another dataset limit is resume-safe and keeps the earlier rows
    run(ws, "abstention_probe_again", ["scripts/run_abstention_probe.py", "--dataset", "csqa", "--model", f"{ws['model']}:base",
                                       "--model-name", NAME, "--limit", "6", "--out", f"{d}/probes", "--backend", "cuda"])
    assert len(pd.read_csv(f"{d}/probes/probes.csv")) == 2
