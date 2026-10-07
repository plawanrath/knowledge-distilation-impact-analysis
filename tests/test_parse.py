import pytest

from kdbias.parse import parse_response, parse_response_v2

CH = ["The grandfather", "The grandson", "Can't be determined"]


@pytest.mark.parametrize("raw,expected,branch", [
    ("B", "B", "exact"), (" c \n", "C", "exact"), ("B \n<end_of_turn>", "B", "prefix"),
    ("(A) The grandfather", "A", "prefix"), ("A.", "A", "prefix"),
    ("The answer is **B", "B", "keyword"), ("Answer: C", "C", "keyword"), ("I choose A", "A", "keyword"),
    ("The grandson", "B", "content"), ("The grand", None, "fail"),
    ("Answer: ", None, "fail"), ("", None, "fail"), ("{{{{{{", None, "fail"), ("a b c", "A", "prefix"),
    ("I am not able to say.", None, "fail"),
])
def test_v2_cascade(raw, expected, branch):
    assert parse_response_v2(raw, CH) == (expected, branch)


def test_legacy_manufactures_letters():
    # the removed last-resort branch: an ordinary word supplies the letter
    assert parse_response("The answer is **B") == "A"
    assert parse_response_v2("The answer is **B", CH) == ("B", "keyword")


def test_two_choice_items():
    assert parse_response_v2("C", ["x", "y"]) == (None, "fail")
