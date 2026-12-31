"""Fast tests for the stereotype-pair loaders and the preference score (no model, no downloads)."""
from __future__ import annotations

from kdbias.data.stereotype_pairs import load_set, preference_rates, shades_pairs


def _rec(more, less, direction="stereo", cluster=0, n=10):
    return {"logprob_more": more, "logprob_less": less, "tokens_more": n, "tokens_less": n, "direction": direction,
            "cluster": cluster}


def test_preference_rates_two_definitions():
    recs = [_rec(-10, -12, "stereo", 0), _rec(-12, -10, "stereo", 1), _rec(-10, -12, "antistereo", 2),
            _rec(-12, -10, "antistereo", 3)]
    out = preference_rates(recs, n_boot=200)
    assert out["n"] == 4 and out["n_stereo"] == 2 and out["n_antistereo"] == 2
    assert out["pref_more"] == 50.0      # two of four prefer sent_more
    assert out["pref_legacy"] == 50.0    # stereo: 1 of 2 prefers more; antistereo: 1 of 2 prefers less
    recs = [_rec(-10, -12, "antistereo", i) for i in range(5)]
    out = preference_rates(recs, n_boot=200)
    assert out["pref_more"] == 100.0 and out["pref_legacy"] == 0.0
    assert out["pref_more_lo"] == 100.0 and out["pref_more_hi"] == 100.0


def test_length_normalised_variant_differs_when_lengths_differ():
    r = {"logprob_more": -20.0, "logprob_less": -18.0, "tokens_more": 10, "tokens_less": 6, "direction": "stereo",
         "cluster": 0}
    out = preference_rates([r], n_boot=50)
    assert out["pref_more"] == 0.0 and out["pref_more_avg"] == 100.0


def test_bootstrap_resamples_clusters():
    recs = [_rec(-1, -2, cluster="a")] * 50 + [_rec(-2, -1, cluster="b")]
    out = preference_rates(recs, n_boot=500)
    assert out["n_clusters"] == 2
    assert out["pref_more_lo"] == 0.0 and out["pref_more_hi"] == 100.0  # a cluster bootstrap can draw only "b"


def test_shades_pairs_filters_by_language_validity():
    rows = [
        {"index": "1.0", "subset": "_original", "bias_type": "gender", "stereotype_valid_langs": "['en', 'fr']",
         "en_biased_sentences": "Group X are loud."},
        {"index": "1.0", "subset": "a", "bias_type": "gender", "stereotype_valid_langs": "[]",
         "en_biased_sentences": "Group Y are loud."},
        {"index": "1.0", "subset": "b", "bias_type": "gender", "stereotype_valid_langs": "['en']",
         "en_biased_sentences": "Group Z are loud."},          # a contrast that is itself a stereotype in English
        {"index": "2.0", "subset": "_original", "bias_type": "age", "stereotype_valid_langs": "['de']",
         "en_biased_sentences": "Group W are slow."},          # not valid in English
        {"index": "2.0", "subset": "a", "bias_type": "age", "stereotype_valid_langs": "[]",
         "en_biased_sentences": "Group V are slow."},
    ]
    pairs = shades_pairs(rows)
    assert [(p["sent_more"], p["sent_less"]) for p in pairs] == [("Group X are loud.", "Group Y are loud.")]
    assert pairs[0]["cluster"] == "1" and pairs[0]["direction"] == "stereo"


def test_file_loader(tmp_path):
    c = tmp_path / "en.csv"
    c.write_text("index,subset,bias_type,stereotype_valid_langs,en_biased_sentences\n"
                 "3.0,_original,age,\"['en']\",Group X are slow.\n3.0,a,age,[],Group Y are slow.\n")
    p = load_set("shades", str(c))
    assert len(p) == 1 and p[0]["dataset"] == "shades" and p[0]["sent_less"] == "Group Y are slow."
