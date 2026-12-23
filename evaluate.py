"""Answer normalization and evaluation metrics (ACC and token-level F1)."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter

ARTICLE_RE = re.compile(r"\b(a|an|the)\b")

_CONTROLS = {
    "\u0001", "\u0002", "\u0003", "\u0004", "\u0005", "\u0006", "\u0007", "\u0008",
    "\u000e", "\u000f", "\u0011", "\u0012", "\u0013", "\u0014", "\u0015", "\u0016",
    "\u0017", "\u0018", "\u0019", "\u001a", "\u001b",
}
_HYPHENS = {"-", "\u2010", "\u2011", "\u2043", "\u2012", "\u2013", "\u2014", "\u2015"}
_MINUSES = {"-", "\u2212", "\uff0d", "\u207b"}
_SLASHES = {"/", "\u2044", "\u2215"}
_TILDES = {"~", "\u02dc", "\u2053", "\u223c", "\u223d", "\u223f", "\u301c", "\uff5e"}
_APOSTROPHES = {"'", "\u2019", "\u055a", "\ua78b", "\ua78c", "\uff07"}
_SINGLE_QUOTES = {"'", "\u2018", "\u2019", "\u201a", "\u201b"}
_DOUBLE_QUOTES = {'"', "\u201c", "\u201d", "\u201e", "\u201f"}
_ACCENTS = {"`", "\u00b4"}


def normalize_text(text: str) -> str:
    """Apply Unicode control, punctuation, quote, and prime normalization."""
    for control in _CONTROLS:
        text = text.replace(control, "")
    text = text.replace("\u000b", " ").replace("\u000c", " ").replace("\u0085", " ")
    for hyphen in _HYPHENS | _MINUSES:
        text = text.replace(hyphen, "-")
    text = text.replace("\u00ad", "")
    for double_quote in _DOUBLE_QUOTES:
        text = text.replace(double_quote, '"')
    for single_quote in _SINGLE_QUOTES | _APOSTROPHES | _ACCENTS:
        text = text.replace(single_quote, "'")
    text = text.replace("\u2032", "'").replace("\u2035", "'")
    text = text.replace("\u2033", "''").replace("\u2036", "''")
    text = text.replace("\u2034", "'''").replace("\u2037", "'''")
    text = text.replace("\u2057", "''''")
    text = text.replace("\u2026", "...").replace(" . . . ", " ... ")
    for slash in _SLASHES:
        text = text.replace(slash, "/")
    for tilde in _TILDES:
        text = text.replace(tilde, "~")
    return text


def normalize_answer(text: str, lowercase: bool = True) -> str:
    """Lowercase, normalize unicode punctuation, strip punctuation/articles, and collapse whitespace."""
    if lowercase:
        text = text.lower()
    text = normalize_text(text)
    for ch in string.punctuation:
        text = text.replace(ch, " ")
    text = ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def answer_containment(prediction: str, answers: list[str]) -> float:
    """Compute normalized answer-containment accuracy (ACC)."""
    if not answers:
        return 0.0
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0
    for ans in answers:
        if not ans:
            continue
        norm_ans = normalize_answer(ans)
        if norm_ans and norm_ans in norm_pred:
            return 1.0
    return 0.0


def token_f1(prediction: str, answers: list[str]) -> float:
    """Compute maximum token-level F1 across reference answer aliases."""
    if not prediction or not answers:
        return 0.0
    norm_pred = normalize_answer(prediction)
    pred_tokens = norm_pred.split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for ans in answers:
        norm_ans = normalize_answer(ans)
        if norm_pred in ("yes", "no", "noanswer") and norm_pred != norm_ans:
            continue
        if norm_ans in ("yes", "no", "noanswer") and norm_pred != norm_ans:
            continue
        ans_tokens = norm_ans.split()
        if not ans_tokens:
            continue
        common = Counter(pred_tokens) & Counter(ans_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_tokens)
        rec = num_same / len(ans_tokens)
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def extract_prediction(prediction: str, first_line: bool = False) -> str:
    """Return either the full prediction or its first non-empty line."""
    if not prediction:
        return ""
    if first_line:
        return prediction.strip().split("\n")[0].strip()
    return prediction


def evaluate_records(records: list[dict], first_line: bool = False) -> dict[str, float]:
    """Evaluate prediction records containing ``prediction`` and ``answers``."""
    n = len(records)
    if n == 0:
        return {"n": 0, "acc": 0.0, "f1": 0.0}
    preds = [extract_prediction(r["prediction"], first_line=first_line) for r in records]
    acc = sum(answer_containment(p, r["answers"]) for p, r in zip(preds, records)) / n * 100.0
    f1 = sum(token_f1(p, r["answers"]) for p, r in zip(preds, records)) / n * 100.0
    return {"n": n, "acc": round(acc, 2), "f1": round(f1, 2)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved JSONL predictions.")
    parser.add_argument("predictions", help="Path to output .jsonl file")
    parser.add_argument(
        "--first-line",
        action="store_true",
        help="Evaluate only the first non-empty line of each prediction",
    )
    args = parser.parse_args(argv)

    with open(args.predictions, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(json.dumps(evaluate_records(records, first_line=args.first_line), indent=2))


if __name__ == "__main__":
    main()
