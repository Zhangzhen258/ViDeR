from __future__ import annotations

import json
import re
from math import isfinite

from word2number import w2n


def _fix_fracs(string):
    head, *fractions = string.split("\\frac")
    parts = [head]
    for fraction in fractions:
        if not fraction.startswith("{"):
            if len(fraction) < 2:
                return string
            numerator, rest = fraction[0], fraction[1:]
            if not rest.startswith("{"):
                rest = "{" + rest[0] + "}" + rest[1:]
            fraction = "{" + numerator + "}" + rest
        parts.extend(("\\frac", fraction))
    return "".join(parts)


def _fix_a_slash_b(string):
    parts = string.split("/")
    if len(parts) != 2:
        return string
    a, b = parts
    try:
        if "sqrt" not in a:
            a = int(a)
        if "sqrt" not in b:
            b = int(b)
    except ValueError:
        return string
    if string != f"{a}/{b}":
        return string
    return f"\\frac{{{a}}}{{{b}}}"


def _fix_sqrt(string):
    _string = re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)
    return _string


def convert_word_number(text: str) -> str:
    try:
        return str(w2n.word_to_num(text))
    except (ValueError, IndexError):
        return text


unit_texts = [
    "east",
    "degree",
    "mph",
    "kmph",
    "ft",
    "m sqaure",
    " m east",
    "sq m",
    "deg",
    "mile",
    "q .",
    "monkey",
    "prime",
    "ratio",
    "profit of rs",
    "rd",
    "o",
    "gm",
    "p . m",
    "lb",
    "tile",
    "per",
    "dm",
    "lt",
    "gain",
    "ab",
    "way",
    "west",
    "a .",
    "b .",
    "c .",
    "d .",
    "e .",
    "f .",
    "g .",
    "h .",
    "t",
    "a",
    "h",
    "no change",
    "men",
    "soldier",
    "pie",
    "bc",
    "excess",
    "st",
    "inches",
    "noon",
    "percent",
    "by",
    "gal",
    "kmh",
    "c",
    "acre",
    "rise",
    "a . m",
    "th",
    "\u03c0 r 2",
    "sq",
    "mark",
    "l",
    "toy",
    "coin",
    "sq . m",
    "gallon",
    "\u00b0 f",
    "profit",
    "minw",
    "yr",
    "women",
    "feet",
    "am",
    "pm",
    "hr",
    "cu cm",
    "square",
    "are",
    "rupee",
    "rounds",
    "cubic",
    "cc",
    "mtr",
    "s",
    "ohm",
    "number",
    "kmph",
    "day",
    "hour",
    "minute",
    "min",
    "second",
    "man",
    "woman",
    "sec",
    "cube",
    "mt",
    "sq inch",
    "mp",
    "\u220f cm \u00b3",
    "hectare",
    "more",
    "sec",
    "unit",
    "cu . m",
    "cm 2",
    "rs .",
    "rs",
    "kg",
    "g",
    "month",
    "km",
    "m",
    "cm",
    "mm",
    "apple",
    "liter",
    "loss",
    "yard",
    "pure",
    "year",
    "increase",
    "decrease",
    "d",
    "less",
    "Surface",
    "litre",
    "pi sq m",
    "s .",
    "metre",
    "meter",
    "inch",
]
unit_texts.extend([t + "s" for t in unit_texts])


def strip_string(string, skip_unit=False):
    string = str(string).strip()
    string = string.replace("\n", "")

    string = string.rstrip(".")

    string = string.replace("\\!", "")

    string = re.sub(r"\\begin\{array\}\{.*?\}", r"\\begin{pmatrix}", string)
    string = re.sub(r"\\end\{array\}", r"\\end{pmatrix}", string)
    string = string.replace("bmatrix", "pmatrix")

    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\neq", "\\ne").replace("\\leq", "\\le").replace("\\geq", "\\ge")

    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("\\{", "{")
    string = string.replace("\\}", "}")

    _string = re.sub(r"\\text{.*?}$", "", string).strip()
    if _string != "" and _string != string:
        string = _string

    if not skip_unit:
        for _ in range(2):
            for unit_text in unit_texts:
                _string = re.sub(r"(^|\W)" + unit_text + r"($|\W)", r"\1\2", string)
                if _string != "":
                    string = _string

    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    string = string.replace("\\$", "")
    string = string.replace("$", "")
    string = string.replace("\\(", "").replace("\\)", "")

    string = convert_word_number(string)

    string = re.sub(r"\\text\{(.*?)\}", r"\1", string)
    for key in ["x=", "y=", "z=", "x\\in", "y\\in", "z\\in", "x\\to", "y\\to", "z\\to"]:
        string = string.replace(key, "")
    string = string.replace("\\emptyset", r"{}")
    string = string.replace("(-\\infty,\\infty)", "\\mathbb{R}")

    string = string.replace("\\%", "")
    string = string.replace("%", "")

    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")

    if (
        string.startswith("{")
        and string.endswith("}")
        and string.isalnum()
        or string.startswith("(")
        and string.endswith(")")
        and string.isalnum()
        or string.startswith("[")
        and string.endswith("]")
        and string.isalnum()
    ):
        string = string[1:-1]

    string = string.replace("infinity", "\\infty")
    if "\\infty" not in string:
        string = string.replace("inf", "\\infty")
    string = string.replace("+\\inity", "\\infty")

    string = string.replace("and", "")
    string = string.replace("\\mathbf", "")

    string = re.sub(r"\\mbox{.*?}", "", string)

    string.replace("'", "")
    string.replace('"', "")

    if "j" in string and "i" not in string:
        string = string.replace("j", "i")

    string = re.sub(r"(\d+)\.0*([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0*$", r"\1", string)

    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    parts = string.split("=")
    if len(parts) == 2 and len(parts[0]) <= 2:
        string = parts[1]

    string = _fix_sqrt(string)
    string = string.replace(" ", "")

    string = _fix_fracs(string)

    string = _fix_a_slash_b(string)

    return string


_BOXED_RE = re.compile(r"\\boxed|boxed", re.IGNORECASE)


def last_boxed_span(pred_str: str):
    text = str(pred_str or "")
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    start = m.start()
    rest = text[m.end() :]
    if rest.startswith("{"):
        stack = 1
        i = 1
        inner_chars = []
        while i < len(rest) and stack:
            c = rest[i]
            if c == "{":
                stack += 1
                inner_chars.append(c)
            elif c == "}":
                stack -= 1
                if stack == 0:
                    i += 1
                    break
                inner_chars.append(c)
            else:
                inner_chars.append(c)
            i += 1
        if stack != 0:
            return None
        return start, m.end() + i, "".join(inner_chars).strip()
    inner = rest.split("$")[0].strip()
    if not inner:
        return None
    consumed = rest.split("$")[0]
    return start, m.end() + len(consumed), inner


_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


def _mcq_text_from_answer_tag(pred: str) -> str | None:
    matches = _ANSWER_TAG_RE.findall(pred)
    if not matches:
        return None
    text = matches[-1].strip()
    return text or None


def choice_answer_clean_gpqa(pred: str, valid_labels=None):
    tag_text = _mcq_text_from_answer_tag(pred)
    if tag_text is None:
        boxed = last_boxed_span(pred)
        if boxed is not None and boxed[2]:
            tag_text = boxed[2]
    pred = tag_text if tag_text is not None else pred
    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    if valid_labels:
        labels = [str(x).strip().upper() for x in valid_labels if str(x).strip()]
        labels = [lab for lab in labels if len(lab) == 1 and lab.isalpha()]
    else:
        labels = list("ABCDEF")
    if not labels:
        labels = list("ABCDEF")
    pattern = "|".join(re.escape(lab) for lab in labels)
    tmp = re.findall(rf"\b({pattern})\b", pred.upper())
    pred = tmp[-1] if tmp else pred.strip().strip(".")
    pred = pred.rstrip(".").rstrip("/")
    return pred


def extract_math_answer(pred_str, use_last_number=True):
    if isinstance(pred_str, tuple):
        for item in pred_str:
            if isinstance(item, str):
                pred_str = item
                break
        else:
            pred_str = str(pred_str)

    elif isinstance(pred_str, (dict, list)):
        pred_str = json.dumps(pred_str)

    elif not isinstance(pred_str, str):
        pred_str = str(pred_str)
    if "final answer is $" in pred_str and "$. I hope" in pred_str:
        tmp = pred_str.split("final answer is $", 1)[1]
        pred = tmp.split("$. I hope", 1)[0].strip()
    elif "boxed" in pred_str:
        ans = pred_str.split("boxed")[-1]
        if len(ans) == 0:
            a = ""
        elif ans[0] == "{":
            stack = 1
            a = ""
            for c in ans[1:]:
                if c == "{":
                    stack += 1
                    a += c
                elif c == "}":
                    stack -= 1
                    if stack == 0:
                        break
                    a += c
                else:
                    a += c
        else:
            a = ans.split("$")[0].strip()
        pred = a
    elif "he answer is" in pred_str:
        pred = pred_str.split("he answer is")[-1].strip()
    elif "final answer is" in pred_str:
        pred = pred_str.split("final answer is")[-1].strip()
    else:
        if use_last_number:
            pattern = r"-?\d*\.?\d+"
            pred = re.findall(pattern, pred_str.replace(",", ""))
            pred = pred[-1] if pred else ""
        else:
            pred = ""

    pred = re.sub(r"\n\s*", "", pred)
    if pred != "" and pred[0] == ":":
        pred = pred[1:]
    if pred != "" and pred[-1] == ".":
        pred = pred[:-1]
    if pred != "" and pred[-1] == "/":
        pred = pred[:-1]
    pred = strip_string(pred)
    return pred


def _parse_capture_number(text):
    if text is None:
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        value = float(text)
        return value if isfinite(value) else None

    raw = str(text).strip()
    if not raw:
        return None

    extracted = extract_math_answer(raw)
    candidates = [extracted, raw]
    for cand in candidates:
        if cand is None:
            continue
        s = str(cand).strip().replace(",", "")
        try:
            value = float(s)
            return value if isfinite(value) else None
        except (TypeError, ValueError):
            pass
        nums = re.findall(r"[-+]?\d*\.?\d+", s)
        if nums:
            try:
                value = float(nums[-1])
                return value if isfinite(value) else None
            except ValueError:
                continue
    return None


def extract_capture_int_label(text) -> str:
    value = _parse_capture_number(text)
    if value is None:
        return ""
    as_float = float(value)
    if as_float < 0:
        return ""
    rounded = round(as_float)
    if abs(as_float - rounded) > 1e-9:
        return ""
    return str(int(rounded))
