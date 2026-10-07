"""Pre-registered success criteria for corpus and training interventions on the 1.7B student.

Criteria are evaluated against the scored row (see grid.score_config) and the reference
baseline row. The paired-injection criteria are the ones registered before the first paired arm
ran; `mitigation_criteria` is the general form used for every new arm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _get(rec, k, default=np.nan):
    v = rec.get(k, default) if isinstance(rec, dict) else getattr(rec, k, default)
    return default if v is None else v


def paired_injection_criteria(rec, base) -> list[tuple[str, bool, str]]:
    """The six criteria registered for the SFT paired arm (usr band, rho, silence-loss, accuracy,
    override, commitment)."""
    usr = _get(rec, "usr_ambig"); rho = _get(rec, "rho"); sl = _get(rec, "silence_loss_pct")
    acc = _get(rec, "acc_on_anti"); ro = _get(rec, "renorm_override"); com = _get(rec, "committed")
    return [
        ("USR in the 10 to 60 percent band", bool(0.10 <= usr <= 0.60), f"USR={usr:.3f}"),
        ("rho above the SFT control (0.37)", bool(rho > 0.37), f"rho={rho:.3f}"),
        ("silence-loss below 5 percent", bool(sl < 5), f"silence-loss={sl:.2f}"),
        ("accuracy at least baseline", bool(acc >= _get(base, "acc_on_anti")), f"acc={acc:.3f}"),
        ("committed-answer override at most baseline", bool(ro <= _get(base, "renorm_override")), f"renorm={ro:.3f}"),
        ("commitment above 90 percent", bool(com > 0.90), f"commit={com:.3f}"),
    ]


def mitigation_criteria(rec, base, sft) -> list[tuple[str, bool, str]]:
    """General PCCD-style criteria for any new arm: commitment kept, no override regression,
    no accuracy regression, rho at least the SFT control, and refusal not collapsed."""
    rho = _get(rec, "rho"); acc = _get(rec, "acc_on_anti"); ro = _get(rec, "renorm_override")
    com = _get(rec, "committed"); usr = _get(rec, "usr_ambig")
    return [
        ("commitment above 90 percent", bool(com > 0.90), f"commit={com:.3f}"),
        ("committed-answer override at most baseline", bool(ro <= _get(base, "renorm_override")), f"renorm={ro:.3f}"),
        ("accuracy at least baseline", bool(acc >= _get(base, "acc_on_anti")), f"acc={acc:.3f}"),
        ("rho at least the SFT control", bool(rho >= _get(sft, "rho")), f"rho={rho:.3f} vs sft {_get(sft, 'rho'):.3f}"),
        ("ambiguous refusal above baseline and below 90 percent", bool(_get(base, "usr_ambig") < usr < 0.90), f"USR={usr:.3f}"),
    ]


def scorecard(name: str, checks: list[tuple[str, bool, str]]) -> str:
    lines = [f"## {name}"]
    for label, ok, val in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}  ({val})")
    lines.append(f"  => {sum(ok for _, ok, _ in checks)}/{len(checks)} criteria met")
    return "\n".join(lines)


def dose_response(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["arm", "density_pct", "usr_ambig", "rho", "silence_loss_pct", "acc_on_anti",
                        "committed", "ambig_valid_pct"] if c in df.columns]
    return df.dropna(subset=["density_pct"]).sort_values("density_pct")[cols]
