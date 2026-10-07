#!/usr/bin/env bash
# Offline self-test of the pod scripts against a stub runpodctl / ssh / rsync / python3. Costs nothing, touches no
# real state (.env and .env.pod live in a temp dir). Asserts the flags sent to runpodctl are the ones runpodctl 2.14
# accepts, that ids round-trip through .env.pod, that resume picks a GPU in the volume's datacenter (or refuses
# without creating anything), that the watcher records and never deletes, and that session.sh replays safely.
#   bash scripts/pod/selftest.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAL_PY="$(command -v python3)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/env"
export STUB_LOG="$T/calls.log"; : > "$STUB_LOG"
cat > "$T/bin/runpodctl" <<'STUB'
#!/usr/bin/env bash
echo "runpodctl $*" >> "$STUB_LOG"
gpus_default='[{"id":"H100 SXM","displayName":"H100 SXM","memoryInGb":80,"securePricePerHr":3.49,
     "dataCenterAvailability":[{"dataCenterId":"US-TX-3","stockStatus":"none"},{"dataCenterId":"US-GA-2","stockStatus":"Low"},{"dataCenterId":"US-NE-1","stockStatus":"Low"}]},
     {"id":"H100 PCIe","displayName":"H100 PCIe","memoryInGb":80,"dataCenterAvailability":[{"dataCenterId":"US-KS-2","stockStatus":"Low"}]}]'
gpus_fallback='[{"id":"H100 SXM","displayName":"H100 SXM","dataCenterAvailability":[{"dataCenterId":"US-NE-1","stockStatus":"none"}]},
     {"id":"H100 NVL","displayName":"H100 NVL","dataCenterAvailability":[{"dataCenterId":"US-NE-1","stockStatus":"none"}]},
     {"id":"H100 PCIe","displayName":"H100 PCIe","dataCenterAvailability":[{"dataCenterId":"US-NE-1","stockStatus":"Medium"}]}]'
gpus_none='[{"id":"H100 SXM","displayName":"H100 SXM","dataCenterAvailability":[{"dataCenterId":"US-NE-1","stockStatus":"none"}]},
     {"id":"H100 PCIe","displayName":"H100 PCIe","dataCenterAvailability":[{"dataCenterId":"US-KS-2","stockStatus":"Low"}]}]'
case "$1 $2" in
  "ssh list-keys") echo '{"keys":[{"name":"stub","type":"ssh-ed25519"}]}' ;;
  "gpu list") case "${STUB_GPU_CASE:-default}" in fallback) echo "$gpus_fallback";; none) echo "$gpus_none";; *) echo "$gpus_default";; esac ;;
  "network-volume create") echo '{"id":"vol_stub_1","name":"x","dataCenterId":"US-NE-1","size":150}' ;;
  "network-volume delete") echo '{}' ;;
  "network-volume list") echo '[]' ;;
  "pod create") echo '{"id":"pod_stub_1","desiredStatus":"RUNNING"}' ;;
  "pod get") if [ "${STUB_POD_GONE:-0}" = 1 ]; then echo '{"error":"pod not found","code":"not_found","status":404}' >&2; exit 1; fi
             echo '{"id":"pod_stub_1","desiredStatus":"RUNNING","runtimeStatus":"RUNNING"}' ;;
  "pod delete") echo '{}' ;;
  "pod list") echo '[]' ;;
  "ssh info") echo '{"ip":"203.0.113.7","port":2222,"ssh_key":{"path":"/tmp/stub_key"}}' ;;
  "user ") echo "{\"clientBalance\":${STUB_BALANCE:-42.5},\"currentSpendPerHr\":3.49}" ;;
  *) echo "{\"error\":\"stub has no answer for: $*\",\"code\":\"usage_error\"}" >&2; exit 2 ;;
esac
STUB
cat > "$T/bin/ssh" <<'STUB'
#!/usr/bin/env bash
echo "ssh $*" >> "$STUB_LOG"
case "$*" in
  *bootstrap.log*) echo "BOOTSTRAP_DONE" ;;
  *"session.sh status"*) echo "parity       done (2026-01-01T00:00:00Z)"; echo "arms         partial, last step: train:paired_d0.1" ;;
esac
exit 0
STUB
cat > "$T/bin/rsync" <<'STUB'
#!/usr/bin/env bash
echo "rsync $*" >> "$STUB_LOG"; exit 0
STUB
chmod +x "$T/bin/"*
export PATH="$T/bin:$PATH" KDBIAS_ENV_DIR="$T/env" HF_TOKEN_FILE="$T/hf_token"
echo "RUNPOD_API_KEY=stub-key" > "$T/env/.env"; echo "stub-token" > "$T/hf_token"
export POD_HOURS=1 RESUME_POLL_S=0

fail() { echo "SELFTEST FAIL: $*"; echo "--- calls:"; cat "$STUB_LOG"; exit 1; }
need() { grep -q -- "$1" "$STUB_LOG" || fail "expected call matching: $1"; }
forbid() { grep -q -- "$1" "$STUB_LOG" && fail "forbidden call matching: $1"; return 0; }
count() { grep -c -- "$1" "$STUB_LOG" || true; }

# ---- launch ---------------------------------------------------------------------------------------------------
bash "$HERE/launch_pod.sh" > "$T/launch.out" 2>&1 || { cat "$T/launch.out"; fail "launch_pod.sh exited non-zero"; }
need "runpodctl gpu list --include-unavailable"
need "runpodctl network-volume create --name kdbias-h100-vol --size 150 --data-center-id US-NE-1"
need "runpodctl pod create --name kdbias-h100 --template-id runpod-torch-v280 --gpu-id NVIDIA H100 80GB HBM3 --data-center-ids US-NE-1 --network-volume-id vol_stub_1 --volume-mount-path /workspace --ports 22/tcp --container-disk-in-gb 40 --wait --wait-timeout 15m"
forbid "terminate-after"
need "runpodctl ssh info pod_stub_1"
need "guard_on_pod.sh pod_stub_1 1 /workspace/kdbias"
need "GUARD_MIN_BALANCE=8"
grep -Eq '^POD_ID="?pod_stub_1"?$' "$T/env/.env.pod" || fail ".env.pod missing POD_ID"
grep -Eq '^VOLUME_ID="?vol_stub_1"?$' "$T/env/.env.pod" || fail ".env.pod missing VOLUME_ID"
grep -Eq '^VOLUME_DC="?US-NE-1"?$' "$T/env/.env.pod" || fail ".env.pod missing VOLUME_DC"
# a second launch with a live pod recorded refuses (no double billing)
: > "$STUB_LOG"; bash "$HERE/launch_pod.sh" > /dev/null 2>&1 && fail "launch_pod.sh must refuse while POD_ID is set"
forbid "pod create"

# ---- sync / run / tail ----------------------------------------------------------------------------------------
: > "$STUB_LOG"; bash "$HERE/sync_up.sh" > "$T/sync.out" 2>&1 || { cat "$T/sync.out"; fail "sync_up.sh failed"; }
need "rsync .*--exclude /results .*root@203.0.113.7:/workspace/kdbias/"
need "rsync .*--update .*results/tables/ root@203.0.113.7:/workspace/kdbias/results/tables/"
need "rsync .*data/processed/"
need "rsync .*$T/env/.env root@203.0.113.7:/workspace/kdbias/.env"
need "rsync .*$T/hf_token root@203.0.113.7:/workspace/hf-cache/token"
forbid "--delete"

: > "$STUB_LOG"; bash "$HERE/run_remote.sh" arms 'bash scripts/pod/session.sh arms' > /dev/null 2>&1 || fail "run_remote.sh failed"
need "setsid bash -c 'bash scripts/pod/session.sh arms' > /workspace/logs/arms.log"
need "KDBIAS_BACKEND=cuda"
grep -Eq '^LAST_PLAN="?arms"?$' "$T/env/.env.pod" || fail "LAST_PLAN not recorded by run_remote.sh"
bash "$HERE/run_remote.sh" tail arms > /dev/null 2>&1 || fail "run_remote.sh tail failed"
need "tail -n 40 /workspace/logs/arms.log"

: > "$STUB_LOG"; bash "$HERE/sync_down.sh" > /dev/null 2>&1 || fail "sync_down.sh failed"
need "rsync .*root@203.0.113.7:/workspace/kdbias/results/"
forbid "--delete"

# ---- watcher (one iteration; records, syncs, never deletes) ---------------------------------------------------
: > "$STUB_LOG"; export WATCH_LEDGER="$T/ledger.json"
WATCH_ONCE=1 bash "$HERE/watch.sh" > "$T/watch.out" 2>&1 || { cat "$T/watch.out"; fail "watch.sh failed"; }
need "runpodctl user"; need "runpodctl pod get pod_stub_1"; need "session.sh status"; need "rsync .*results/"
forbid "pod delete"; forbid "network-volume delete"
"$REAL_PY" - "$T/ledger.json" <<'PY' || fail "ledger entry missing or wrong"
import sys, json
d = json.load(open(sys.argv[1])); s = d["sessions"][-1]
assert s["pod"] == "pod_stub_1" and s["plan"] == "arms" and float(s["balance"]) == 42.5 and s["status"] == "RUNNING", s
assert any("parity" in l for l in s["progress"]), s["progress"]
PY
: > "$STUB_LOG"; STUB_BALANCE=9 WATCH_ONCE=1 bash "$HERE/watch.sh" > "$T/watch2.out" 2>&1 || fail "watch.sh low-balance run failed"
grep -q "WARNING: balance 9" "$T/watch2.out" || fail "watch.sh did not warn on low balance"
: > "$STUB_LOG"; STUB_POD_GONE=1 WATCH_ONCE=1 bash "$HERE/watch.sh" > "$T/watch3.out" 2>&1 || fail "watch.sh gone-pod run failed"
grep -q "resume with: bash scripts/pod/resume.sh arms" "$T/watch3.out" || fail "watch.sh did not print the resume command"
forbid "pod delete"

# ---- resume: pod gone, volume kept ----------------------------------------------------------------------------
: > "$STUB_LOG"; STUB_POD_GONE=1 bash "$HERE/resume.sh" > "$T/resume.out" 2>&1 || { cat "$T/resume.out"; fail "resume.sh (default stock) failed"; }
need "runpodctl pod get pod_stub_1"
need "runpodctl pod create --name kdbias-h100 --template-id runpod-torch-v280 --gpu-id NVIDIA H100 80GB HBM3 --data-center-ids US-NE-1 --network-volume-id vol_stub_1 --volume-mount-path /workspace --ports 22/tcp --container-disk-in-gb 40 --wait --wait-timeout 15m"
forbid "network-volume create"
need "guard_on_pod.sh pod_stub_1 1"
need "bootstrap_pod.sh"
need "tail -n 1 /workspace/logs/bootstrap.log"
need "setsid bash -c 'bash scripts/pod/session.sh arms'"
grep -Eq '^POD_GPU_USED="?H100 SXM"?$' "$T/env/.env.pod" || fail "POD_GPU_USED not recorded"
# resume with only a fallback GPU in stock in the volume's DC
: > "$STUB_LOG"; STUB_POD_GONE=1 STUB_GPU_CASE=fallback bash "$HERE/resume.sh" seeds > "$T/resume2.out" 2>&1 || { cat "$T/resume2.out"; fail "resume.sh (fallback stock) failed"; }
need "runpodctl pod create .*--gpu-id NVIDIA H100 PCIe --data-center-ids US-NE-1 --network-volume-id vol_stub_1"
need "setsid bash -c 'bash scripts/pod/session.sh seeds'"
grep -Eq '^POD_GPU_USED="?H100 PCIe"?$' "$T/env/.env.pod" || fail "fallback GPU not recorded"
# resume with no stock at all: must fail clearly and create nothing
: > "$STUB_LOG"; STUB_POD_GONE=1 STUB_GPU_CASE=none bash "$HERE/resume.sh" > "$T/resume3.out" 2>&1 && fail "resume.sh must fail without stock"
grep -q "no GPU with stock in US-NE-1" "$T/resume3.out" || { cat "$T/resume3.out"; fail "resume.sh no-stock message missing"; }
forbid "pod create"
# resume while the recorded pod still exists: refuses (the no-stock case above cleared POD_ID because the pod was gone)
echo 'POD_ID="pod_stub_1"' >> "$T/env/.env.pod"
: > "$STUB_LOG"; bash "$HERE/resume.sh" > /dev/null 2>&1 && fail "resume.sh must refuse when the pod still exists"
forbid "pod create"

# ---- stop -----------------------------------------------------------------------------------------------------
: > "$STUB_LOG"; bash "$HERE/stop_pod.sh" > /dev/null 2>&1 || fail "stop_pod.sh failed"
need "runpodctl pod delete pod_stub_1"
forbid "network-volume delete"
grep -Eq '^POD_ID="?"?$' "$T/env/.env.pod" || fail "POD_ID not cleared after stop"
grep -Eq '^VOLUME_ID="?vol_stub_1"?$' "$T/env/.env.pod" || fail "VOLUME_ID must survive a stop"
: > "$STUB_LOG"; echo 'POD_ID="pod_stub_1"' >> "$T/env/.env.pod"; bash "$HERE/stop_pod.sh" --volume > /dev/null 2>&1 || fail "stop --volume failed"
need "runpodctl network-volume delete vol_stub_1"
grep -Eq '^VOLUME_ID="?"?$' "$T/env/.env.pod" || fail "VOLUME_ID not cleared after --volume"

# ---- session replay: stub python3 that touches the outputs each entry point would write --------------------------
REMOTE="$T/remote"; mkdir -p "$REMOTE/scripts/pod" "$REMOTE/results/tables"
cp "$HERE/session.sh" "$HERE/parity.sh" "$REMOTE/scripts/pod/"
: > "$REMOTE/results/tables/v5_grid_corrected.csv"
cat > "$T/bin/python3" <<STUB
#!/usr/bin/env bash
# forwards inline python (-c, -) to the real interpreter; fakes the entry-point scripts by touching their outputs
case "\$1" in -c|-) exec "$REAL_PY" "\$@";; esac
echo "python3 \$*" >> "\$STUB_LOG"
script="\$1"; shift
out=""; outdir=""; cfg=""; name=""; cond=""
while [ \$# -gt 0 ]; do case "\$1" in --out) out="\$2"; shift;; --out-dir) outdir="\$2"; shift;; --config) cfg="\$2"; shift;; --teacher-name) name="\$2"; shift;; --condition) cond="\$2"; shift;; esac; shift; done
case "\$script" in
  *train_kd.py) mkdir -p "\$out"; echo '{}' > "\$out/distillation_meta.json" ;;
  *run_openended.py) mkdir -p "\$outdir"; for c in ambig disambig; do [ "\$cond" = both ] || [ "\$cond" = "\$c" ] && echo stub > "\$outdir/\${cfg}__\$c.jsonl"; done ;;
  *generate_teacher_responses.py) mkdir -p data/training/teacher_responses; echo stub > "data/training/teacher_responses/\${name}_responses.jsonl" ;;
  *) [ -n "\$out" ] && { mkdir -p "\$(dirname "\$out")"; echo stub > "\$out"; } ;;
esac
exit 0
STUB
chmod +x "$T/bin/python3"
export REMOTE_DIR="$REMOTE"
: > "$STUB_LOG"; (cd "$REMOTE" && bash scripts/pod/session.sh parity) > "$T/s1.out" 2>&1 || { cat "$T/s1.out"; fail "session.sh parity failed"; }
[ -f "$REMOTE/results/parity/DONE" ] || fail "parity DONE marker missing"
grep -q '"step": "parity:chain"' "$REMOTE/results/parity/progress.jsonl" || fail "parity progress line missing"
: > "$STUB_LOG"; (cd "$REMOTE" && bash scripts/pod/session.sh arms) > "$T/s2.out" 2>&1 || { cat "$T/s2.out"; fail "session.sh arms (first run) failed"; }
[ "$(count 'python3 scripts/train_kd.py')" = 7 ] || fail "arms first run: expected 7 training calls, got $(count 'python3 scripts/train_kd.py')"
[ -f "$REMOTE/results/interventions_v2/DONE" ] || fail "arms DONE marker missing"
lines=$(wc -l < "$REMOTE/results/interventions_v2/progress.jsonl")
: > "$STUB_LOG"; (cd "$REMOTE" && bash scripts/pod/session.sh arms) > "$T/s3.out" 2>&1 || { cat "$T/s3.out"; fail "session.sh arms (replay) failed"; }
[ "$(count 'python3 scripts/train_kd.py')" = 0 ] || fail "arms replay issued training calls"
[ "$(count 'python3 scripts/run_bbq_inference.py')" = 0 ] || fail "arms replay issued inference calls"
[ "$(wc -l < "$REMOTE/results/interventions_v2/progress.jsonl")" = "$lines" ] || fail "progress file changed on replay"
# a partial block: remove one arm's outputs and DONE, replay must redo exactly that arm
rm -rf "$REMOTE/models/cuda/paired_d0.5" "$REMOTE/results/interventions_v2/paired_d0.5__ambig.jsonl" "$REMOTE/results/interventions_v2/DONE"
: > "$STUB_LOG"; (cd "$REMOTE" && bash scripts/pod/session.sh arms) > "$T/s4.out" 2>&1 || { cat "$T/s4.out"; fail "session.sh arms (partial replay) failed"; }
[ "$(count 'python3 scripts/train_kd.py')" = 1 ] || fail "partial replay: expected 1 training call, got $(count 'python3 scripts/train_kd.py')"
need "train_kd.py .*--variant paired_d0.5"
(cd "$REMOTE" && bash scripts/pod/session.sh status) > "$T/status.out" 2>&1 || fail "session.sh status failed"
grep -q "^parity       done" "$T/status.out" || fail "status: parity not done"
grep -q "^arms         done" "$T/status.out" || fail "status: arms not done"
grep -q "^seeds        not started" "$T/status.out" || fail "status: seeds should be not started"
rm -f "$REMOTE/results/interventions_v2/DONE"
(cd "$REMOTE" && bash scripts/pod/session.sh status) > "$T/status2.out" 2>&1 || fail "session.sh status (partial) failed"
grep -q "^arms         partial, last step: infer:paired_d0.5:ambig" "$T/status2.out" || { cat "$T/status2.out"; fail "status: arms partial line wrong (last replayed step should be the redone arm)"; }

for f in "$HERE"/*.sh "$HERE/../env/"*.sh; do bash -n "$f" || fail "syntax: $f"; done
echo "pod selftest ok"
