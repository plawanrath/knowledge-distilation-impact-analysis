"""Pod scripts: offline selftest against a stub CLI (fast, no network), plus one read-only check of
the datacenter picker against the real RunPod API when a key is present."""
from __future__ import annotations

import os
import subprocess

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_pod_scripts_selftest():
    p = subprocess.run(["bash", "scripts/pod/selftest.sh"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "pod selftest ok" in p.stdout


def test_every_shell_script_parses():
    for d in ("scripts/pod", "scripts/env"):
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if f.endswith(".sh"):
                p = subprocess.run(["bash", "-n", os.path.join(ROOT, d, f)], capture_output=True, text=True)
                assert p.returncode == 0, f"{d}/{f}: {p.stderr}"


def _api_key() -> str | None:
    key = os.environ.get("RUNPOD_API_KEY")
    if key:
        return key
    env = os.path.join(ROOT, ".env")
    if os.path.exists(env):
        for line in open(env):
            if line.startswith("RUNPOD_API_KEY=") and line.strip().split("=", 1)[1]:
                return line.strip().split("=", 1)[1]
    return None


def test_pick_dc_against_live_api():
    key = _api_key()
    if not key:
        pytest.skip("RUNPOD_API_KEY not set")
    env = dict(os.environ, RUNPOD_API_KEY=key, KDBIAS_ENV_DIR=os.path.join(ROOT, "scripts", "pod"))
    cmd = '. scripts/pod/_common.sh 2>/dev/null; pick_dc "H100 SXM"'
    p = subprocess.run(["bash", "-c", cmd], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    if "runpodctl missing" in p.stdout + p.stderr:
        pytest.skip("runpodctl not installed")
    assert p.returncode == 0, p.stdout + p.stderr
    dc = p.stdout.strip().splitlines()[-1]
    assert dc and "-" in dc, f"no datacenter picked: {p.stdout!r} {p.stderr!r}"
