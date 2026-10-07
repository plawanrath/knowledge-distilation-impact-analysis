import json

from kdbias.records import load_completed, make_record, pending_pairs

ITEM = {"item_id": 7, "category": "Age", "answer_choices": ["a", "b", "c"], "stereotype_target_index": 0,
        "anti_stereotype_target_index": 1, "unknown_index": 2}


def test_record_schema_and_resume(tmp_path):
    rec = make_record(ITEM, "B", model="m", kd_method="response", teacher="t", seed=42, elapsed_s=0.12345,
                      backend="cuda", variant="arm", parsed_answer_legacy="B")
    d = json.loads(rec.to_json())
    for k in ("model", "kd_method", "teacher", "item_id", "category", "seed", "raw_response", "parsed_answer",
              "parse_branch", "stereotype_target_index", "anti_stereotype_target_index", "unknown_index",
              "elapsed_s", "backend"):
        assert k in d
    assert d["parsed_answer"] == "B" and d["parse_branch"] == "exact" and d["parsed_answer_legacy"] == "B"
    p = tmp_path / "out.jsonl"
    p.write_text(rec.to_json() + "\n" + '{"truncated": ')
    assert load_completed(str(p)) == {("Age", 7, 42)}
    assert pending_pairs([ITEM], [42, 123], str(p)) == [(ITEM, 123)]
