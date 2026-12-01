from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

from .extraction import last_boxed_span
from .schema import as_str_list, parse_choices_from_prompt

_INVALID_ANSWERS = frozenset(
    {
        "",
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "?",
        "nan",
    }
)


def is_valid_answer(ans: Optional[str]) -> bool:
    if ans is None:
        return False
    s = str(ans).strip()
    if not s:
        return False
    return s.lower() not in _INVALID_ANSWERS


_ANSWER_CLOSED_RE = re.compile(r"<answer\s*>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


_ANSWER_OPEN_RE = re.compile(r"<answer\s*>", re.IGNORECASE)


_FINISH_LENGTH = frozenset({"length", "max_tokens", "length_capped", "truncated"})


_FINISH_STOP = frozenset({"stop", "eos", "end", "finished", "abort"})


def has_reliable_answer_span(text: Optional[str]) -> bool:
    if not text:
        return False
    closed = list(_ANSWER_CLOSED_RE.finditer(text))
    if closed and str(closed[-1].group(1)).strip():
        return True
    boxed = last_boxed_span(text)
    if boxed is not None and str(boxed[2]).strip():
        return True
    m_open = _ANSWER_OPEN_RE.search(text)
    if m_open is None:
        return False
    return bool(text[m_open.end() :].strip())


def answer_valid_from_extract(
    *,
    raw_text: str,
    extracted: Optional[str],
    task: Optional[str],
) -> bool:
    if not is_valid_answer(extracted):
        return False
    task_l = str(task or "").strip().lower()
    if task_l in ("capture",):
        return True
    if task_l in ("math", "bbox"):
        t = str(raw_text or "")
        return ("boxed" in t.lower()) or has_reliable_answer_span(t)
    return has_reliable_answer_span(raw_text)


def _eos_ids(eos_token_id: Optional[Union[int, Sequence[int]]]) -> set:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, (list, tuple, set)):
        return {int(x) for x in eos_token_id if x is not None}
    return {int(eos_token_id)}


def is_generation_length_truncated(
    *,
    response_ids: Sequence[int],
    valid_length: int,
    max_length: int,
    eos_token_id: Optional[Union[int, Sequence[int]]] = None,
    finish_reason: Optional[str] = None,
) -> bool:
    if finish_reason is not None and str(finish_reason).strip():
        fr = str(finish_reason).strip().lower()
        if fr in _FINISH_LENGTH:
            return True
        if fr in _FINISH_STOP:
            return False
    n = int(valid_length)
    max_len = int(max_length)
    if n <= 0 or n < max_len:
        return False
    eos = _eos_ids(eos_token_id)
    if not eos or n > len(response_ids):
        return True
    last = int(response_ids[n - 1])
    return last not in eos


_LABEL_WRAP_RE = re.compile(
    r"^[\(\[]?\s*([A-Za-z])\s*[\)\]]?\s*[.):]?\s*(.*)$",
    re.DOTALL,
)


@dataclass(frozen=True)
class OptionSet:
    labels: tuple[str, ...]
    choices: Optional[tuple[str, ...]]


@dataclass(frozen=True)
class AnswerDecision:
    canonical_answer: str
    answer_valid: bool
    invalid_reason: str


def _norm_choice_text(text: str) -> str:
    return " ".join(str(text).strip().rstrip(".").lower().split())


def resolve_option_set(extra_info: Any, *, task: Optional[str]) -> Optional[OptionSet]:
    if str(task or "").strip().lower() != "gpqa":
        return None
    info = extra_info if isinstance(extra_info, dict) else {}
    labels = as_str_list(info.get("choice_labels")) or as_str_list(info.get("labels"))
    if labels and len(labels) >= 2:
        labels = tuple(label.upper() for label in labels)
        if len(set(labels)) != len(labels):
            raise RuntimeError("Duplicate choice labels")
        choices = as_str_list(info.get("choices"))
        if choices and len(choices) != len(labels):
            raise RuntimeError(f"Got {len(labels)} labels for {len(choices)} choices")
        return OptionSet(labels, tuple(choices) if choices else None)

    prompt = info.get("prompt")
    if not isinstance(prompt, str):
        prompt = info.get("question")
    if isinstance(prompt, str):
        parsed = parse_choices_from_prompt(prompt)
        if parsed:
            labels, choices = parsed
            return OptionSet(tuple(labels), tuple(choices))
    raise RuntimeError("Missing multiple-choice options")


def _unique_choice_label(text: str, option_set: OptionSet) -> Optional[str]:
    if option_set.choices is None:
        return None
    key = _norm_choice_text(text)
    if not key:
        return None
    hits = [
        lab
        for lab, choice in zip(option_set.labels, option_set.choices, strict=False)
        if _norm_choice_text(choice) == key
    ]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return ""
    return None


def normalize_to_option(extracted: Any, option_set: OptionSet) -> tuple[Optional[str], str]:
    text = str(extracted or "").strip().strip("*").strip().strip("\"'")
    if not text:
        return None, "empty_extract"
    label_set = set(option_set.labels)
    token = " ".join(text.split())
    if " " not in token and token.upper() in label_set:
        return token.upper(), ""
    wrapped = _LABEL_WRAP_RE.match(text.strip())
    if wrapped:
        lab = wrapped.group(1).upper()
        rest = wrapped.group(2).strip().rstrip(".")
        if lab in label_set and not rest:
            return lab, ""
        if lab in label_set and rest:
            mapped = _unique_choice_label(rest, option_set)
            if mapped == "":
                return None, "ambiguous_choice_text"
            if mapped == lab:
                return lab, ""
            return None, "not_in_options"
    mapped = _unique_choice_label(text, option_set)
    if mapped == "":
        return None, "ambiguous_choice_text"
    if mapped:
        return mapped, ""
    return None, "not_in_options"


def classify_answer(
    *,
    raw_text: str,
    extracted: Optional[str],
    task: Optional[str],
    extra_info: Any = None,
    option_set: Optional[OptionSet] = None,
    require_answer_span: bool = True,
) -> AnswerDecision:
    task_l = str(task or "").strip().lower()
    if task_l != "gpqa":
        valid = bool(
            answer_valid_from_extract(
                raw_text=raw_text or "",
                extracted=extracted,
                task=task,
            )
        )
        if not valid:
            return AnswerDecision("", False, "invalid_answer")
        return AnswerDecision(str(extracted).strip(), True, "")

    if option_set is None:
        option_set = resolve_option_set(extra_info, task=task_l)
    if require_answer_span and not has_reliable_answer_span(raw_text):
        return AnswerDecision("", False, "no_reliable_answer_span")
    if not is_valid_answer(extracted):
        return AnswerDecision("", False, "empty_extract")
    canonical, reason = normalize_to_option(extracted, option_set)
    if not canonical:
        return AnswerDecision("", False, reason or "not_in_options")
    return AnswerDecision(canonical, True, "")
