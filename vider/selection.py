from collections import Counter
from typing import Sequence

KEEP_VISUAL = "keep_visual"
KEEP_ZERO = "keep_zero"
EXCLUDE = "exclude"


def answer_frequencies(answers, valid):
    if len(answers) != len(valid):
        raise ValueError("Answers and vote eligibility must have equal lengths")
    keys = [str(answer or "").strip() if ok else "" for answer, ok in zip(answers, valid, strict=False)]
    counts = Counter(key for key in keys if key)
    total = sum(counts.values())
    return [counts[key] / total if key else 0.0 for key in keys]


def row_action(
    *,
    answer_valid: bool,
    analysis_scoreable: bool,
    truncated: bool,
) -> tuple[str, str]:
    if answer_valid and analysis_scoreable:
        return KEEP_VISUAL, "scoreable"
    if (not answer_valid) and (not truncated):
        return KEEP_ZERO, "invalid_answer"
    if truncated:
        return EXCLUDE, "truncated_unscored"
    return EXCLUDE, "unevaluable_analysis"


def select_in_order(actions: Sequence[str], n_slots: int) -> list[int]:
    chosen: list[int] = []
    limit = int(n_slots)
    for index, action in enumerate(actions):
        if action == EXCLUDE:
            continue
        chosen.append(int(index))
        if len(chosen) >= limit:
            break
    return chosen
