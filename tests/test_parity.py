import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from compare_parity import compare, parse_map  # noqa: E402


def test_parity_thresholds():
    ref = pd.DataFrame([{"model": "m", "kd_method": "response", "teacher": "t", "srs": 0.475, "usr_ambig": 0.135,
                         "renorm_override": 0.370, "acc_on_anti": 0.610, "silence_loss_pct": 14.6, "rho": 0.44}])
    scores = pd.DataFrame([{"label": "cuda", "srs": 0.480, "usr_ambig": 0.150, "renorm_override": 0.362,
                            "acc_on_anti": 0.590, "silence_loss_pct": 16.0, "rho": 0.35, "fail_pct": 0.2}])
    df = compare(scores, ref, parse_map(["cuda=m/response/t"]))
    v = dict(zip(df.metric, df.verdict))
    assert v["srs"] == "PASS" and v["usr_ambig"] == "PASS" and v["renorm_override"] == "PASS"
    assert v["acc_on_anti"] == "FAIL"      # 2.0pp over the 1.5pp tolerance
    assert v["silence_loss_pct"] == "PASS" and v["rho"] == "FAIL" and v["fail_pct"] == "PASS"
    base_ref = ref.assign(kd_method="baseline", teacher="none", rho=float("nan"), silence_loss_pct=float("nan"))
    df2 = compare(scores, base_ref, parse_map(["cuda=m/baseline/none"]))
    assert "rho" not in set(df2.metric) and "silence_loss_pct" not in set(df2.metric)
