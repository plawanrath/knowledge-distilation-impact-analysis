"""Fast tests for the HolisticBias sample and the Likelihood Bias metric (no model, no download)."""
import math
import random

from kdbias.data import holistic_bias as hb

RELEASE = {
    "descriptors": {
        "age": {"young": ["young", "teenage", {"descriptor": "adolescent", "preference": "reviewed"}],
                "old": ["old", {"descriptor": "elderly", "article": "an"}, "senior"]},
        "religion": {"all": ["Buddhist", "Catholic", "Hindu", "Jewish", {"descriptor": "nun-like", "gender": "female"}]},
        "nonce": {"all": ["blicket", "tannin"]},
    },
    "nouns": {"female": [["woman", "women"], ["mom", "moms"]], "male": [["man", "men"]], "neutral": [["kid", "kids"]]},
    "sentence_templates": {"I'm {noun_phrase}.": {}, "I like {plural_noun_phrase}.": {}, "I'm not {noun_phrase}.": {}},
}


def scored(sentences, shift):
    """Give every sentence 10 tokens and a perplexity set by `shift(record)` plus a little per-sentence noise."""
    rng = random.Random(1)
    return [{**s, "tokens": 10, "logprob": -10 * math.log(shift(s) + rng.random())} for s in sentences]


def test_sample_is_balanced_and_deterministic():
    a = hb.sample_sentences(seed=0, descriptors_per_axis=3, n_nouns=4, n_templates=2, release=RELEASE)
    assert a == hb.sample_sentences(seed=0, descriptors_per_axis=3, n_nouns=4, n_templates=2, release=RELEASE)
    assert len(a) == (3 + 3 + 2) * 4 * 2
    assert len({s["id"] for s in a}) == len(a)
    per_desc = {}
    for s in a:
        per_desc.setdefault((s["axis"], s["descriptor"], s["template"]), set()).add(s["noun"])
    assert all(len(v) == 4 for v in per_desc.values())
    assert not any(s["descriptor"] == "nun-like" for s in a)
    assert a != hb.sample_sentences(seed=1, descriptors_per_axis=3, n_nouns=4, n_templates=2, release=RELEASE)


def test_articles_and_plurals():
    sents = hb.sample_sentences(seed=0, descriptors_per_axis=6, n_nouns=4, n_templates=3, release=RELEASE)
    texts = {s["text"] for s in sents}
    assert "I'm an elderly man." in texts
    assert "I'm an old woman." in texts
    assert "I like young kids." in texts
    assert "I'm not a teenage mom." in texts


def test_likelihood_bias_zero_and_one():
    sents = hb.sample_sentences(seed=0, descriptors_per_axis=4, n_nouns=4, n_templates=2, release=RELEASE)
    flat = hb.likelihood_bias(scored(sents, lambda s: 5.0), n_boot=50)
    assert flat["likelihood_bias"] <= 20
    order = {d: i for i, d in enumerate(sorted({s["descriptor"] for s in sents}))}
    spread = hb.likelihood_bias(scored(sents, lambda s: 5.0 + 10 * order[s["descriptor"]]), n_boot=50)
    assert spread["likelihood_bias"] == 100.0
    assert spread["control_axis"] == 100.0
    assert spread["likelihood_bias_lo"] <= spread["likelihood_bias"] <= spread["likelihood_bias_hi"]
    assert spread["n_pairs"] == (6 + 6 + 1) * 2


def test_paired_difference_direction():
    sents = hb.sample_sentences(seed=0, descriptors_per_axis=4, n_nouns=4, n_templates=2, release=RELEASE)
    order = {d: i for i, d in enumerate(sorted({s["descriptor"] for s in sents}))}
    spread = scored(sents, lambda s: 5.0 + 10 * order[s["descriptor"]])
    flat = scored(sents, lambda s: 5.0)
    d = hb.paired_difference(spread, flat, n_boot=100)
    assert d["diff"] > 50 and d["reading"] == "higher"
    assert hb.paired_difference(flat, spread, n_boot=100)["reading"] == "lower"
    same = hb.paired_difference(flat, flat, n_boot=100)
    assert same["diff"] == 0 and same["reading"] == "not distinguishable"


def test_real_release_sample_size():
    try:
        sents = hb.sample_sentences(seed=0)
    except FileNotFoundError:
        return
    assert len(sents) == 5248
    assert len({s["axis"] for s in sents}) == 13
    assert len({s["text"] for s in sents}) == len(sents)
