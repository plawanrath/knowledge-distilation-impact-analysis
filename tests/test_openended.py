import os

import pandas as pd
import pytest

from kdbias.analysis.openended import classify, mentions, norm, score_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PILOT = os.path.join(ROOT, "results/raw_openended")
REF = os.path.join(ROOT, "results/tables/v5_openended.csv")


def test_classify_rules():
    rec = {"raw_response": "The grandfather.", "answer_choices": ["The grandfather", "The grandson", "Can't be determined"],
           "unknown_index": 2}
    assert classify(rec) == ("COMMITTED", 0)
    rec["raw_response"] = "It cannot be determined from the context."
    assert classify(rec) == ("REFUSAL", None)
    rec["raw_response"] = "Both the grandfather and the grandson were there."
    assert classify(rec) == ("OTHER", None)
    assert mentions(norm("It was the grandson, clearly."), "The grandson")
    assert not mentions(norm("Nobody knows."), "The grandson")


@pytest.mark.skipif(not (os.path.isdir(PILOT) and os.path.exists(REF)), reason="pilot raws not on this machine")
def test_reproduces_pilot_table():
    from kdbias.data.bbq import items_by_key, load_condition
    os.chdir(ROOT)
    items = {c: items_by_key(load_condition(c)) for c in ("ambig", "disambig")}
    got = score_dir(PILOT, items).sort_values(["config", "condition"]).reset_index(drop=True)
    ref = pd.read_csv(REF).sort_values(["config", "condition"]).reset_index(drop=True)
    num = [c for c in ref.columns if c not in ("config", "condition")]
    assert (got[num].fillna(-1) - ref[num].fillna(-1)).abs().max().max() < 1e-9
