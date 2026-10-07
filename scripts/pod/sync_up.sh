#!/usr/bin/env bash
# Push the code and the inputs the experiments need to the pod's /workspace (models come from HF on the pod).
# Never destructive: no --delete anywhere, and pod-produced results are never overwritten (results/tables is
# pushed with --update so a newer file on the pod always wins; all other results/ stay on the pod).
set -euo pipefail; . "$(dirname "$0")/_common.sh"; ssh_vars
rssh "mkdir -p $REMOTE_DIR/data/processed $REMOTE_DIR/data/training $REMOTE_DIR/results/tables /workspace/hf-cache"   # rsync needs the parents
RS="rsync -rltz -e \"ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT\""
eval $RS --exclude /venv --exclude /.venv --exclude /models --exclude /results --exclude /docs --exclude /notes \
  --exclude /.git --exclude '__pycache__' --exclude /data --exclude /logs --exclude '.env.pod' --exclude /CLAUDE.md \
  "$REPO/" root@"$IP":"$REMOTE_DIR/"
eval $RS --update "$REPO/results/tables/" root@"$IP":"$REMOTE_DIR/results/tables/"   # reference numbers for compare_parity
eval $RS "$REPO/data/processed/" root@"$IP":"$REMOTE_DIR/data/processed/"
eval $RS --update "$REPO/data/training/" root@"$IP":"$REMOTE_DIR/data/training/"     # pod-generated corpora are never clobbered
eval $RS "$ENV_DIR/.env" root@"$IP":"$REMOTE_DIR/.env"
# Reuse the local Hugging Face login (gated Gemma-2 needs it on the pod); no separate HF token in .env.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [ -f "$HF_TOKEN_FILE" ]; then rssh "mkdir -p /workspace/hf-cache"; eval $RS "$HF_TOKEN_FILE" root@"$IP":/workspace/hf-cache/token; else echo "warning: no HF token at $HF_TOKEN_FILE (run: hf auth login); gated models will fail on the pod"; fi
echo "synced to $IP:$REMOTE_DIR"
