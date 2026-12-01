from __future__ import annotations

import re
from typing import Any, Sequence

_OPTION_RE = re.compile(
    r"^[ \t]*(?:\([ \t]*([A-Za-z])[ \t]*\)|([A-Za-z])[ \t]*[.):])\s*(.*?)[ \t]*$",
    re.MULTILINE,
)


def as_str_list(values: Any) -> list[str] | None:
    if isinstance(values, str):
        text = values.strip()
        return [text] if text else None
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, Sequence):
        out = [str(v).strip() for v in values if str(v).strip()]
        return out or None
    return None


def resolve_mcq_schema(extra_info: Any) -> tuple[list[str], list[str]] | None:
    if not isinstance(extra_info, dict):
        return None
    if extra_info.get("is_mcq") is False:
        return None

    labels = as_str_list(extra_info.get("choice_labels")) or as_str_list(extra_info.get("labels"))
    choices = as_str_list(extra_info.get("choices"))
    if labels is not None and choices is not None and len(labels) == len(choices) and len(labels) >= 2:
        labels = [lab.upper() for lab in labels]
        return labels, choices

    prompt = extra_info.get("prompt")
    if not isinstance(prompt, str):
        return None
    return parse_choices_from_prompt(prompt)


def parse_choices_from_prompt(prompt: str) -> tuple[list[str], list[str]] | None:
    options = {}
    for match in _OPTION_RE.finditer(prompt):
        label = (match[1] or match[2]).upper()
        options.setdefault(label, match[3].strip().rstrip("."))
    if len(options) < 2:
        return None
    return list(options), list(options.values())
