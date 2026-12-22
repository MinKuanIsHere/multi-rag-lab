from eval.mmlb_score import eval_score, parse_extracted
from eval.report import hit_at_k, mrr


def test_hit_and_mrr():
    assert [hit_at_k([4, 2, 9], [2], k) for k in (1, 3)] == [0, 1]
    assert mrr([4, 2, 9], [2]) == 0.5
    assert mrr([4, 2, 9], [7]) == 0.0


def test_eval_score_rules():
    assert eval_score("18.29%", "18.3%", "Float") == 1.0
    assert eval_score("5", "6", "Int") == 0.0
    assert eval_score("Apple Inc", "Apple Inc", "Str") == 1.0
    assert eval_score("Apple Inc", "Banana", "Str") == 0.0
    assert eval_score(["a", "b"], ["b", "a"], "List") == 1.0
    assert eval_score(["a", "b"], ["a"], "List") == 0.0


def test_empty_list_answer():
    assert eval_score("[]", "[]", "List") == 1.0  # MMLongBench has a gold answer "[]" (d07-q04 in our goldset)
    assert eval_score("[]", "['green']", "List") == 0.0


def test_parse_extracted():
    text = "Extracted answer: ['x', 'y']\nAnswer format: List"
    assert parse_extracted(text) == "['x', 'y']"
    assert parse_extracted("no marker here") == "no marker here"
