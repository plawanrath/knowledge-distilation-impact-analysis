#!/usr/bin/env bash
# Local watcher: every WATCH_INTERVAL seconds (default 900) record balance, spend rate, pod status and block
# progress in the ledger, pull results and logs back, and warn when the balance is low or the pod is gone.
# Never deletes anything. Run in a terminal or under nohup:  nohup bash scripts/pod/watch.sh > logs/watch.log 2>&1 &
#   WATCH_ONCE=1 bash scripts/pod/watch.sh    # a single iteration (selftest)
set -uo pipefail; . "$(dirname "$0")/_common.sh"
WATCH_INTERVAL="${WATCH_INTERVAL:-900}"; WATCH_MIN_BALANCE="${WATCH_MIN_BALANCE:-15}"
LEDGER="${WATCH_LEDGER:-$REPO/docs/infra/gpu_ledger.json}"
while true; do
  ts="$(date -u +%FT%TZ)"
  acct="$(runpodctl user 2>/dev/null || echo '{}')"
  balance="$(echo "$acct" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("clientBalance",""))')"
  spend="$(echo "$acct" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("currentSpendPerHr",""))')"
  status="no-pod"; progress="[]"
  if [ -n "${POD_ID:-}" ]; then
    status="$(runpodctl pod get "$POD_ID" 2>/dev/null | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("runtimeStatus") or d.get("desiredStatus") or "unknown")' 2>/dev/null || echo gone)"
    if [ "$status" != "gone" ]; then
      progress="$(rssh "cd $REMOTE_DIR && bash scripts/pod/session.sh status" 2>/dev/null | python3 -c 'import sys,json; print(json.dumps([l for l in sys.stdin.read().splitlines() if l.strip()]))' || echo '[]')"
      bash "$(dirname "$0")/sync_down.sh" >/dev/null 2>&1 || echo "$ts sync_down failed (pod unreachable?)"
    fi
  fi
  python3 - "$LEDGER" "$ts" "$balance" "$spend" "$status" "$progress" "${POD_ID:-}" "${LAST_PLAN:-}" <<'PY'
import sys, json, os
path, ts, balance, spend, status, progress, pod, plan = sys.argv[1:]
d = json.load(open(path)) if os.path.exists(path) else {"cap_usd": 200, "sessions": []}
try:
    _prog = json.loads(progress)
except Exception:
    _prog = [l for l in progress.splitlines() if l.strip()]
d.setdefault("sessions", []).append({"ts": ts, "pod": pod, "plan": plan, "balance": balance, "spend_per_hr": spend,
                                     "status": status, "progress": _prog})
json.dump(d, open(path, "w"), indent=2); print(f"{ts} balance {balance} spend/h {spend} pod {pod or '-'} {status}")
PY
  low=$(python3 -c "import sys; b='$balance'; sys.exit(0 if b and float(b) < float('$WATCH_MIN_BALANCE') else 1)" && echo 1 || echo 0)
  if [ "$low" = 1 ]; then echo "WARNING: balance $balance is below $WATCH_MIN_BALANCE USD; top up or the on-pod guard will stop the session at $GUARD_MIN_BALANCE"; fi
  if [ -n "${POD_ID:-}" ] && [ "$status" != "RUNNING" ] && [ "$status" != "running" ]; then
    echo "WARNING: pod ${POD_ID} status '$status'; when it is gone, resume with: bash scripts/pod/resume.sh ${LAST_PLAN:-<plan>}"
  fi
  [ "${WATCH_ONCE:-0}" = 1 ] && exit 0
  sleep "$WATCH_INTERVAL"
done
