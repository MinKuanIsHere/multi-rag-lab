from rag_api.rerank import RERANK_PROMPT, build_messages, parse_ranking


def test_parse_clean():
    assert parse_ranking('{"ranking": [3, 1, 2]}', 3) == [2, 0, 1]


def test_parse_messy():
    assert parse_ranking('Sure! {"ranking": [2, 2, 9, 1]} done', 4) == [1, 0, 2, 3]


def test_parse_failure():
    assert parse_ranking("I think page 4", 4) is None
    assert parse_ranking('{"ranking": "x"}', 4) is None


def test_messages_label_candidates_not_pages():
    question = [{"type": "text", "text": "Question: what?"}]
    candidates = [[{"type": "text", "text": "alpha text"}], [{"type": "text", "text": "beta text"}]]
    messages = build_messages(question, candidates)
    assert messages[0] == {"role": "system", "content": RERANK_PROMPT}
    texts = [p["text"] for p in messages[1]["content"] if p["type"] == "text"]
    assert "[candidate 1]" in texts and "[candidate 2]" in texts
    assert texts.index("[candidate 1]") < texts.index("alpha text") < texts.index("[candidate 2]")
    assert not any("[p." in t for t in texts)
