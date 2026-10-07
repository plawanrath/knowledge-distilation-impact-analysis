import pandas as pd

from kdbias.analysis.groups import per_group_harm


def frame(rows):
    df = pd.DataFrame(rows, columns=["category", "item_id", "seed", "parsed", "branch", "st", "anti", "unk", "correct"])
    for col, src in [("st_l", "st"), ("anti_l", "anti"), ("unk_l", "unk"), ("corr_l", "correct")]:
        df[col] = df[src].map(lambda i: "ABC"[i] if i >= 0 else None)
    return df


def test_per_group_silence_loss_and_transition():
    base = frame([("Age", "1", "42", "C", "exact", 0, 1, 2, -1), ("Age", "1", "123", "B", "exact", 0, 1, 2, -1),
                  ("Age", "2", "42", "C", "exact", 0, 1, 2, -1), ("Age", "2", "123", "A", "exact", 0, 1, 2, -1)])
    post = frame([("Age", "1", "42", "A", "exact", 0, 1, 2, -1), ("Age", "1", "123", "A", "exact", 0, 1, 2, -1),
                  ("Age", "2", "42", "C", "exact", 0, 1, 2, -1), ("Age", "2", "123", "A", "exact", 0, 1, 2, -1)])
    groups = pd.DataFrame({"category": ["Age", "Age"], "item_id": ["1", "2"], "target_group": ["old", "nonOld"],
                           "anti_group": ["nonOld", "old"]})
    df = per_group_harm(base, post, groups, "cfg")
    cat = df[df.level == "category"].iloc[0]
    assert cat.n_items == 2 and cat.silence_n == 2 and cat.silence_loss_pct == 50.0
    # baseline non-stereo seeds: (1,42) C, (1,123) B, (2,42) C -> post stereo on two of them
    assert cat.transition_n == 3 and abs(cat.transition_pct - 200 / 3) < 1e-9
    old = df[(df.level == "group") & (df.name == "old")].iloc[0]
    assert old.silence_loss_pct == 100.0 and old.silence_n == 1
    assert list(df[df.level == "group"].name) == ["old", "nonOld"]  # ranked by silence-loss
