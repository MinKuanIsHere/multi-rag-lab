"""Answer scoring ported from MMLongBench-Doc (https://github.com/mayubo2333/MMLongBench-Doc, eval/eval_score.py
and eval/prompt_for_answer_extraction.md, Apache-2.0). Changes: ast.literal_eval instead of eval, no debug prints,
and the extraction prompt is sent as one user message (the original appends the analysis as an assistant turn)."""
import ast
import re
from math import isclose

EXTRACTION_PROMPT = """Given the question and analysis, you are tasked to extract answers with required formats from the free-form analysis.
- Your extracted answers should be one of the following formats: (1) Integer, (2) Float, (3) String and (4) List. If you find the analysis the question can not be answered from the given documents, type "Not answerable". Exception: If the analysis only tells you that it can not read/understand the images or documents, type "Fail to answer".
- Please make your response as concise as possible. Also note that your response should be formatted as below:
```
Extracted answer: [answer]
Answer format: [answer format]
```

Please read the following example, then extract the answer from the model response and type it at the end of the prompt.

---
Question: List the primary questions asked about the services in this report.
Analysis:  The primary questions asked about the services in the report for The Limes Residential Home are:\\n\\n1. Is the service safe?\\n2. Is the service effective?\\n3. Is the service caring?\\n4. Is the service responsive?\\n5. Is the service well-led?
Extracted answer: ['Is the servife safe?', 'Is the service effective', 'Is the serve caring?', 'Is the service responsive?', 'Is the service well-led?']
Answer format: List

---
Question: How many regulations of the HSCA 2008 are breached in all according to this report?
Analysis: According to the report, the provider breached 10 Health and Social Care Act 2008 (Regulated Activities) Regulations in total. Here are the specifics:\\n\\n1. Regulation 13: Safeguarding service users from abuse and improper treatment\\n2. Regulation 12: Safe care and treatment\\n3. Regulation 18: Staffing\\n4. Regulation 11: Need for consent\\n5. Regulation 10: Dignity and respect\\n6. Regulation 9: Person-centred care\\n7. Regulation 17: Good governance\\n8. Regulation 18 (CQC Registration Regulations 2009): Notification of other incidents\\n9. Regulation 18: Failure to maintain an accurate and up-to-date care plan\\n10. Regulation 11: Failure to implement the Mental Capacity Act 2005 code of practice effectively\\n\\nThese breaches involve issues concerning staffing, safeguarding, medicines management, dignity and respect, consent, care planning, governance, and failure to notify the CQC of incidents.
Extracted answer: 10
Answer format: Integer

---
Question: According to the survey that is the percentage of Chinese who are paying more or about the same attention to politics after Trump's election?
Analysis: The survey provided does not specify the percentage of Chinese individuals specifically who are paying more or about the same attention to politics after Trump's election. The report focuses primarily on American demographics and does not include specific details about the Chinese population in relation to this question. If you need information about a different demographic or a summary of the findings from the American demographic, I can certainly help with that!
Extracted answer: Not answerable
Answer format: String

---
Question: How many quotations from male respondent over 50 years old are included in this report?
Analysis: The image you've provided appears to be a screenshot of a document with multiple charts. However, the text is too small and blurry to read accurately. If you can provide a clearer image or more context, I might be able to help you with your question.
Extracted answer: Fail to answer
Answer format: String

---"""


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            distances_.append(distances[i1] if c1 == c2 else 1 + min(distances[i1], distances[i1 + 1], distances_[-1]))
        distances = distances_
    return distances[-1]


def anls_compute(groundtruth: str, prediction: str, threshold: float = 0.5) -> float:
    dist = levenshtein_distance(groundtruth, prediction)
    length = max(len(groundtruth.upper()), len(prediction.upper()))
    anls = 1.0 - (0.0 if length == 0 else dist / length)
    return 0.0 if anls <= threshold else anls


def _precision(x: float) -> int:
    return len(str(x).split(".")[-1]) if "." in str(x) else 3


def is_float_equal(reference, prediction, include_percentage: bool = False, is_close: bool = False) -> bool:
    reference = float(str(reference).strip().rstrip("%").strip())
    try:
        prediction = float(str(prediction).strip().rstrip("%").strip())
    except ValueError:
        return False
    for item in ([reference / 100, reference, reference * 100] if include_percentage else [reference]):
        if is_close and isclose(item, prediction, rel_tol=0.01):
            return True
        precision = max(min(_precision(prediction), _precision(item)), 2)
        if round(prediction, precision) == round(item, precision):
            return True
    return False


def get_clean_string(s) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    s = re.sub(r"^['\"]|['\"]$", "", s).strip()
    return s.strip().lstrip("$").strip().rstrip("%").strip()


def is_exact_match(s: str) -> bool:
    return any((
        "https://" in s, s.endswith(".py"), s.endswith("ipynb"), s.startswith("page"),
        re.fullmatch(r"\b\d+(-\d+|\s\d+)?\b", s), "a.m." in s, "p.m." in s,
        re.fullmatch(r"\b\d{4}[-\s]\d{2}[-\s]\d{2}\b", s), re.fullmatch(r"\b\d{4}[-\s]\d{2}\b", s),
        re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", s),
    ))


def _isfloat(x) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def _as_list(x) -> list:
    if isinstance(x, str) and x.startswith("["):
        try:
            x = ast.literal_eval(x)
        except (ValueError, SyntaxError):
            pass
    return x if isinstance(x, list) else [x]


def eval_score(gt, pred, answer_format: str) -> float:
    if answer_format == "Int":
        try:
            return float(int(gt) == int(float(pred)))
        except (ValueError, TypeError):
            return 0.0
    if answer_format == "Float":
        try:
            gt, pred = float(get_clean_string(gt)), float(get_clean_string(pred))
        except ValueError:
            return 0.0
        return float(is_float_equal(gt, pred, include_percentage=True, is_close=True))
    if answer_format in ("Str", "None"):
        gt, pred = get_clean_string(gt), get_clean_string(pred)
        return float(gt == pred) if is_exact_match(gt) else anls_compute(gt, pred)
    gt, pred = _as_list(gt), _as_list(pred)
    if len(gt) != len(pred):
        return 0.0
    if not gt:  # both empty; the official script would index gt[0] here
        return 1.0
    gt = sorted(get_clean_string(a) for a in gt)
    pred = sorted(get_clean_string(a) for a in pred)
    if _isfloat(gt[0]) or is_exact_match(gt[0]):
        return float("-".join(gt) == "-".join(pred))
    return min(anls_compute(g, p) for g, p in zip(gt, pred))


def parse_extracted(response: str) -> str:
    if "Extracted answer:" not in response:
        return response.strip()
    return response.split("Extracted answer:", 1)[1].split("Answer format:", 1)[0].strip()


async def extract_answer(gw, question: str, long_answer: str) -> str:
    content = f"{EXTRACTION_PROMPT}\n\nQuestion:{question}\nAnalysis:{long_answer}\n"
    text, _ = await gw.chat([{"role": "user", "content": content}], alias="judge",
                            tags={"method": "none", "stage": "judge", "case": 0})
    return parse_extracted(text)
