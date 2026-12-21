"""Listwise rerank: one call shows the question and every candidate, the model returns the candidate order.

Candidates are numbered, never labelled by page number, so the reranker cannot prefer a page by its number."""
import json
import re

RERANK_PROMPT = (
    "You rank document pages by how useful they are for answering the question. You get the question, then "
    "candidates labelled [candidate 1], [candidate 2], ... Reply with only a JSON object "
    '{"ranking": [candidate numbers, most useful first]} that lists every candidate once.'
)
_OBJECT = re.compile(r"\{[^{}]*\"ranking\"[^{}]*\}", re.S)


def build_messages(question_parts: list[dict], candidates: list[list[dict]]) -> list[dict]:
    content = list(question_parts)
    for i, parts in enumerate(candidates, 1):
        content += [{"type": "text", "text": f"[candidate {i}]"}, *parts]
    return [{"role": "system", "content": RERANK_PROMPT}, {"role": "user", "content": content}]


def parse_ranking(reply: str, n: int) -> list[int] | None:
    """0-based candidate order: valid numbers once, in the order given, then the missing ones in original order."""
    for match in _OBJECT.finditer(reply or ""):
        try:
            ranking = json.loads(match.group(0))["ranking"]
        except (ValueError, KeyError):
            continue
        if not isinstance(ranking, list):
            continue
        order = [x - 1 for x in dict.fromkeys(ranking) if isinstance(x, int) and 1 <= x <= n]
        return order + [i for i in range(n) if i not in order]
    return None
