# Running on a RunPod H100

Batch jobs only: no ports, no served endpoint. Success is a log line plus files on the network
volume, which persist after the pod is removed.

## Prerequisites (once)
- `runpodctl` without sudo: download the release binary to `~/.local/bin/runpodctl` (`curl -sL -o ~/.local/bin/runpodctl https://github.com/runpod/runpodctl/releases/download/v2.14.0/runpodctl-darwin-arm64 && chmod +x ~/.local/bin/runpodctl`), then `runpodctl update`; `_common.sh` adds that directory to PATH. The `cli.runpod.net` installer needs sudo.
- `bash scripts/pod/selftest.sh` runs every script here against a stub CLI (no cost, no real state) and is part of the fast test suite; `bash scripts/env/rehearsal.sh` additionally rehearses every pod command with tiny models on this machine.
- `.env` in the repo root with `RUNPOD_API_KEY=` (copy `.env.example`; gitignored; `.env.pod` holds the pod and
  volume ids). No Hugging Face token goes in `.env`: `sync_up.sh` copies the token written by `hf auth login` on this
  machine (`~/.cache/huggingface/token`) to the pod's `HF_HOME`. Gemma and Mistral are gated on the Hub: accept their
  terms with that same account.
- Register an SSH key before the first pod: `runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub`.

## Session loop
```bash
bash scripts/pod/launch_pod.sh                 # volume (once) + pod with --wait; picks a datacenter with stock; POD_HOURS arms the guard
bash scripts/pod/sync_up.sh                    # code, data/processed, data/training, .env, the local HF token
bash scripts/pod/run_remote.sh bootstrap 'bash scripts/pod/bootstrap_pod.sh'
bash scripts/pod/run_remote.sh tail bootstrap  # wait for BOOTSTRAP_DONE (BOOTSTRAP_FAILED means a gate failed)
bash scripts/pod/run_remote.sh parity 'bash scripts/pod/session.sh parity'   # blocks: parity | logit_inset | arms | seeds | openended
bash scripts/pod/run_remote.sh tail parity     # PARITY_DONE exit=0 means G0 passed; results/parity/DONE records the verdict
bash scripts/pod/sync_down.sh                  # results/ and logs back to the Mac
bash scripts/pod/stop_pod.sh                   # frees the GPU; the volume keeps hf-cache, models, results
```
`run_remote.sh` sets `HF_HOME=/workspace/hf-cache` and `KDBIAS_BACKEND=cuda` and detaches the job with
`setsid`, so it survives the SSH session; monitor with `tail`. Re-running any entry point resumes: training
skips a finished `distillation_meta.json`, inference skips completed (category, item, seed) records.

## Price (fetched 2026-09-29)
Secure Cloud H100 80GB SXM is USD 3.49 per hour after the September 2026 repricing; H100 PCIe 80GB is USD 2.89
per hour (set `POD_GPU="NVIDIA H100 PCIe"` to use it). Network volume storage bills per GB-month. The default
`POD_HOURS=12` arms an on-pod self-terminate guard that deletes the pod (not the volume); `runpodctl` 2.14 has no `--terminate-after` flag.

## Sizing
LoRA on the 1.7B student over the 51,760-row corpus takes roughly one to two hours per configuration on an H100
(three epochs, batch 16); the 3.8B student about twice that. BBQ inference for one configuration (12,148 items,
five seeds, five tokens) is minutes under vLLM. Budget the whole planned set well under 100 GPU-hours.

## If the pod dies (safe resume)
The volume keeps everything (`/workspace`: repo, hf-cache, `models/cuda` incl. in-flight `ckpt/`, `results/` with
per-block `progress.jsonl` and `DONE`, logs, pip cache). Training checkpoints every `--ckpt-every` optimizer steps
(atomic, resumable bit for bit); inference resumes per record; `session.sh` skips finished steps.
```bash
bash scripts/pod/resume.sh [plan]     # new pod on the same volume (first GPU in POD_GPU_PREF with stock in the volume's DC),
                                      # guard armed, sync_up (never --delete), fast bootstrap, relaunch LAST_PLAN or <plan>
bash scripts/pod/watch.sh             # local loop (15 min): ledger entry, sync_down, warnings + the resume command; WATCH_ONCE=1 for one pass
```
Guard on the pod (`guard_on_pod.sh`, armed by launch and resume): wall clock `POD_HOURS` plus a balance check every
10 minutes; below `GUARD_MIN_BALANCE` (8 USD) it SIGTERMs the session (training checkpoints and exits 3), waits up
to 5 minutes, records the reason in `/workspace/logs/guard_stop_reason`, deletes the pod, never the volume.
`selftest.sh` covers launch, sync, run, watcher, resume (preferred GPU, fallback GPU, no stock), stop, and a
session replay with a stub `python3`; `tests/test_pod_rehearsal.py` covers the checkpoint, signal and record paths.

## SSH key requirements (learned on the first launch)
- The key must be **passphrase-free** for scripted use: `ssh_vars` runs non-interactively and cannot unlock a key. Register a
  dedicated key (`runpodctl ssh add-key --key-file ~/.ssh/<key>.pub`) and set `POD_SSH_KEY=~/.ssh/<key>` in `.env`.
- RunPod injects the account's public keys into a pod **only at creation**. Adding a key afterwards and restarting the pod
  does not help; delete and recreate the pod (the volume persists).
- `runpodctl ssh info` reports a key path under `~/.runpod/ssh/` that may not exist; `ssh_vars` falls back to `POD_SSH_KEY`,
  then `~/.ssh/id_ed25519`.
- `pod create --gpu-id` wants the API id (`NVIDIA H100 80GB HBM3`), not the display name (`H100 SXM`); `gpu_api_id` maps it.
- Network volumes exist only in some datacenters (the API error lists them); `POD_DC_PREF` holds that list, US first.
