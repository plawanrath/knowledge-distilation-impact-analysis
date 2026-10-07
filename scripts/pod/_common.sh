#!/usr/bin/env bash
# Shared helpers for the RunPod scripts. Source, do not run.
# Reads RUNPOD_API_KEY from .env; pod state lives in .env.pod (both gitignored).
# Hugging Face auth on the pod comes from this machine's `hf auth login` token file, synced by sync_up.sh.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
command -v runpodctl >/dev/null 2>&1 || export PATH="$HOME/.local/bin:$PATH"   # release binary lives here (no sudo install)
ENV_DIR="${KDBIAS_ENV_DIR:-$REPO}"                  # selftest.sh points this at a temp dir so no real state is touched
set -a; [ -f "$ENV_DIR/.env" ] && . "$ENV_DIR/.env"; [ -f "$ENV_DIR/.env.pod" ] && . "$ENV_DIR/.env.pod"; set +a
: "${RUNPOD_API_KEY:?set RUNPOD_API_KEY in .env}"
command -v runpodctl >/dev/null || { echo "runpodctl missing: see scripts/pod/README.md (no-sudo install)"; exit 1; }
POD_NAME="${POD_NAME:-kdbias-h100}"
POD_GPU="${POD_GPU:-H100 SXM}"                       # id from `runpodctl gpu list`; "H100 PCIe" is the cheaper tier
POD_TEMPLATE="${POD_TEMPLATE:-runpod-torch-v280}"    # official PyTorch template (torch 2.8, CUDA 12.8.1, ubuntu 24.04)
POD_DC_PREF="${POD_DC_PREF:-US-NE-1,US-CA-2,US-IL-1,US-TX-3,US-CO-1,US-MO-2,US-NC-2,CA-MTL-3,CA-MTL-4,EU-NL-1,EU-FR-1,EUR-IS-3,AP-JP-1}"  # ONLY datacenters that support network volumes (API error lists them); first with GPU stock wins
POD_GPU_PREF="${POD_GPU_PREF:-H100 SXM,H100 NVL,H100 PCIe,A100 SXM 80GB,A100 PCIe 80GB}"  # resume.sh: first GPU with stock in the volume's DC
GUARD_MIN_BALANCE="${GUARD_MIN_BALANCE:-8}"          # on-pod guard stops the session and deletes the pod below this balance (USD)
POD_VOLUME_GB="${POD_VOLUME_GB:-150}"
POD_HOURS="${POD_HOURS:-12}"                         # on-pod self-terminate guard for one session
REMOTE_DIR="${REMOTE_DIR:-/workspace/kdbias}"

save_state() { # save_state KEY VALUE
  touch "$ENV_DIR/.env.pod"; grep -v "^$1=" "$ENV_DIR/.env.pod" > "$ENV_DIR/.env.pod.tmp" || true
  printf '%s="%s"\n' "$1" "$2" >> "$ENV_DIR/.env.pod.tmp"; mv "$ENV_DIR/.env.pod.tmp" "$ENV_DIR/.env.pod"   # quoted: values may contain spaces
}
json_field() { # json_field KEY: value of KEY from the LAST JSON object in stdin (the CLI may print progress lines around it)
  python3 -c '
import sys, json, re
raw = sys.stdin.read(); objs = []
for m in re.finditer(r"\{", raw):
    try:
        obj, end = json.JSONDecoder().raw_decode(raw[m.start():]); objs.append(obj)
    except Exception:
        pass
for o in reversed(objs):
    if isinstance(o, dict) and sys.argv[1] in o: print(o[sys.argv[1]]); sys.exit(0)
print("")' "$1"; }
PICK_DC_PY='
import sys, json
gpu, pref = sys.argv[1], sys.argv[2].split(",")
data = json.load(sys.stdin); items = data if isinstance(data, list) else data.get("gpus") or data.get("data") or []
for g in items:
    if g.get("id") == gpu or g.get("displayName") == gpu:
        stock = {a.get("dataCenterId") or a.get("id"): (a.get("stockStatus") or a.get("status") or "none")
                 for a in g.get("dataCenterAvailability", [])}
        for dc in pref:
            if stock.get(dc, "none").lower() not in ("none", "unavailable", ""):
                print(dc); sys.exit(0)
        sys.stderr.write(f"no stock for {gpu} in {pref}; available: {stock}\n"); sys.exit(1)
sys.stderr.write(f"gpu id {gpu!r} not in runpodctl gpu list\n"); sys.exit(1)
'
pick_dc() { # pick_dc GPU -> first datacenter in POD_DC_PREF where the GPU has stock (secure cloud)
  runpodctl gpu list --include-unavailable | python3 -c "$PICK_DC_PY" "$1" "$POD_DC_PREF"
}
PICK_GPU_PY='
import sys, json
dc, pref = sys.argv[1], sys.argv[2].split(",")
data = json.load(sys.stdin); items = data if isinstance(data, list) else data.get("gpus") or data.get("data") or []
stock = {}
for g in items:
    gid = g.get("id") or g.get("displayName")
    for a in g.get("dataCenterAvailability", []):
        if (a.get("dataCenterId") or a.get("id")) == dc:
            stock[gid] = (a.get("stockStatus") or a.get("status") or "none")
for gpu in pref:
    if stock.get(gpu, "none").lower() not in ("none", "unavailable", ""):
        print(gpu); sys.exit(0)
sys.stderr.write(f"no stock in {dc} for any of {pref}; stock there: {stock}\n"); sys.exit(1)
'
pick_gpu_in_dc() { # pick_gpu_in_dc DC -> first GPU in POD_GPU_PREF with stock in that datacenter
  runpodctl gpu list --include-unavailable | python3 -c "$PICK_GPU_PY" "$1" "$POD_GPU_PREF"
}
pod_create() { # pod_create GPU DC VOLUME_ID -> pod id (blocks until SSH answers). GPU is a display name; the API wants the gpuId.
  local out
  out="$(runpodctl pod create --name "$POD_NAME" --template-id "$POD_TEMPLATE" --gpu-id "$(gpu_api_id "$1")" \
    --data-center-ids "$2" --network-volume-id "$3" --volume-mount-path /workspace \
    --ports "22/tcp" --container-disk-in-gb 40 --wait --wait-timeout 15m 2>&1)" || { echo "pod create failed: $out" >&2; return 1; }
  printf '%s' "$out" | json_field id
}
arm_guard() { # arm_guard: copy guard_on_pod.sh to the pod and start it detached (wall clock + low balance)
  rssh "mkdir -p $REMOTE_DIR/scripts/pod /workspace/logs && cat > $REMOTE_DIR/scripts/pod/guard_on_pod.sh" < "$REPO/scripts/pod/guard_on_pod.sh"
  rssh "cd $REMOTE_DIR && chmod +x scripts/pod/guard_on_pod.sh && GUARD_MIN_BALANCE=$GUARD_MIN_BALANCE setsid bash scripts/pod/guard_on_pod.sh $POD_ID $POD_HOURS $REMOTE_DIR >> /workspace/logs/guard.log 2>&1 < /dev/null & echo GUARD_ARMED"
}
SSH_INFO_PY="
import sys, json
d = json.load(sys.stdin); k = d.get('ssh_key') or {}
print('IP=%s PORT=%s KEY=%s' % (d['ip'], d['port'], k.get('path') or '~/.ssh/id_ed25519'))
"
gpu_api_id() { # gpu_api_id "H100 SXM" -> the gpuId string `pod create --gpu-id` expects (display names are rejected)
  case "$1" in
    "H100 SXM") echo "NVIDIA H100 80GB HBM3" ;; "H100 PCIe") echo "NVIDIA H100 PCIe" ;; "H100 NVL") echo "NVIDIA H100 NVL" ;;
    "A100 SXM"|"A100 SXM 80GB") echo "NVIDIA A100-SXM4-80GB" ;; "A100 PCIe"|"A100 PCIe 80GB") echo "NVIDIA A100 80GB PCIe" ;;
    NVIDIA*) echo "$1" ;;
    *) runpodctl datacenter list | python3 -c 'import sys,json; d=json.load(sys.stdin); it=d if isinstance(d,list) else d.get("data",d)
for dc in it:
    for g in dc.get("gpuAvailability",[]):
        if g.get("displayName")==sys.argv[1]: print(g.get("gpuId")); raise SystemExit
print(sys.argv[1])' "$1" ;;
  esac
}
SSH_INFO_PY='
import sys, json
d = json.load(sys.stdin); k = d.get("ssh_key") or {}
print("IP=%s PORT=%s KEY=%s" % (d["ip"], d["port"], k.get("path") or ""))
'
ssh_vars() { # sets IP PORT KEY from `runpodctl ssh info`; the key path it reports may not exist locally, so fall back
  eval "$(runpodctl ssh info "$POD_ID" | python3 -c "$SSH_INFO_PY")"
  if [ -n "${POD_SSH_KEY:-}" ]; then KEY="$POD_SSH_KEY"; fi
  if [ ! -f "$KEY" ]; then
    for cand in "$HOME/.ssh/id_ed25519" "$HOME/.ssh/id_rsa"; do [ -f "$cand" ] && { KEY="$cand"; break; }; done
  fi
  [ -f "$KEY" ] || { echo "no usable SSH private key (set POD_SSH_KEY in .env)"; return 1; }
}
rssh() { ssh_vars; ssh -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$PORT" root@"$IP" "$@"; }
