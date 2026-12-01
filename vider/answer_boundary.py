import re
from typing import Optional, Tuple

_TEX_OPTION = r"\\text\s*\{\s*[A-Z]\s*\}"
_TEX_OPTION_LINE = re.compile(
    rf"(?m)^[ \t]*(?:\$\$\s*{_TEX_OPTION}\s*\$\$|\$\s*{_TEX_OPTION}\s*\$"
    rf"|\\\[\s*{_TEX_OPTION}\s*\\\]|\\\(\s*{_TEX_OPTION}\s*\\\))"
    r"[ \t]*[.!]?[ \t]*(?=\r?$)"
)
_OPTION_LIST_LINE = re.compile(r"(?m)^[ \t]*(?:\*\*)?[A-Z][.)][ \t]+")
_ANSWER_DECLARATION_LINE = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?(?:(?:the\s+)?(?:final\s+|correct\s+)?"
    r"answer\s*(?:is\s*:?|:)\s*)(?:\*\*)?\s*[A-Z](?:\*\*)?"
    r"[ \t]*[.!]?[ \t]*(?:\*\*)?[ \t]*\r?$"
)


def _tex_option_prefix(text: str) -> Optional[Tuple[int, int]]:
    matches = list(_TEX_OPTION_LINE.finditer(text))
    if len(matches) != 1 or text[matches[0].end() :].strip():
        return None
    prefix = text[: matches[0].start()]
    if re.search(r"\\box\b", prefix) or _OPTION_LIST_LINE.search(prefix) or _ANSWER_DECLARATION_LINE.search(prefix):
        return None
    lo, hi = len(prefix) - len(prefix.lstrip()), len(prefix.rstrip())
    if hi <= lo or not re.search(r"\w", prefix[lo:hi]):
        return None
    return lo, hi


def final_answer_prefix(text: str) -> Optional[Tuple[int, int]]:
    if re.search(r"</?(?:analysis|think|answer)\b|\\boxed\b", text, re.I):
        return None
    tex_prefix = _tex_option_prefix(text)
    if tex_prefix is not None:
        return tex_prefix
    if re.search(r"\\box\b", text):
        boxes = list(re.finditer(r"\\box\s*\{([^{}]+)\}", text))
        if len(boxes) != 1 or len(re.findall(r"\\box\b", text)) != 1:
            return None
        box = boxes[0]
        if not re.fullmatch(r"\s*(?:[A-Z]|[-+]?\d+(?:\.\d+)?)\s*", box[1]):
            return None
        if not re.fullmatch(r"[\s$.*]*(?:\\[\])])?[\s$.*]*", text[box.end() :]):
            return None
        start = box.start()
        while start and text[start - 1] in "$ \t":
            start -= 1
    else:
        explicit = list(
            re.finditer(
                r"(?im)^[ \t]*(?:\*\*)?(?:(?:the\s+)?(?:final\s+|correct\s+)?"
                r"answer\s*(?:is\s*:?|:)\s*)(?:\*\*)?\s*"
                r"(?:[A-Z]|[-+]?\d+(?:\.\d+)?)(?:\*\*)?[ \t]*[.!]?[ \t]*(?:\*\*)?\s*\Z",
                text,
            )
        )
        option = re.search(r"\n[ \t]*\n[ \t]*(?:\*\*)?[A-Z][.)][ \t]+[^\n]+\s*\Z", text)
        if explicit:
            start = explicit[-1].start()
        elif option:
            start = option.start()
        else:
            return None
        prefix = text[:start]
        if re.search(r"(?im)^[ \t]*(?:\*\*)?[A-Z][.)][ \t]+|(?:final|correct)?\s*answer\s*(?:is|:)", prefix):
            return None
    lo = len(text) - len(text.lstrip())
    hi = len(text[:start].rstrip())
    if hi <= lo or not re.search(r"\w", text[lo:hi]):
        return None
    return lo, hi
