from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate

import torch

from .answer_boundary import final_answer_prefix
from .extraction import last_boxed_span

_ANALYSIS_OPEN = re.compile(r"<analysis\s*>", re.IGNORECASE)
_ANALYSIS_CLOSE = re.compile(r"</analysis\s*>", re.IGNORECASE)
_ANSWER_OPEN = re.compile(r"<answer\s*>", re.IGNORECASE)


@dataclass
class AnalysisSpanInfo:
    mask: torch.Tensor
    hit: bool


def _valid_contrast_mask(response_mask, responses, eos_token_id, pad_token_id=None):
    mask = response_mask.bool().reshape(-1)
    if responses is None:
        return mask
    ids = responses.reshape(-1).to(mask.device)
    eos_ids = (eos_token_id,) if isinstance(eos_token_id, int) else eos_token_id or ()
    for special_id in eos_ids:
        mask = mask & (ids != special_id)
    if pad_token_id is not None:
        mask = mask & (ids != pad_token_id)
    return mask


def _analysis_bounds(text: str) -> tuple[int, int] | None:
    opening = _ANALYSIS_OPEN.search(text)
    if opening:
        start = opening.end()
        closing = _ANALYSIS_CLOSE.search(text, start) or _ANSWER_OPEN.search(text, start)
        if closing is None:
            return None
        end = closing.start()
        if _ANALYSIS_OPEN.search(text, start, end) or not text[start:end].strip():
            return None
        return start, end

    prefix = final_answer_prefix(text)
    if prefix is not None:
        return prefix
    boxed = last_boxed_span(text)
    if boxed and boxed[2]:
        head = text[: boxed[0]]
        if head.strip():
            return len(head) - len(head.lstrip()), len(head.rstrip())
    return None


def locate_analysis_span(responses: torch.Tensor, valid_mask: torch.Tensor, tokenizer) -> AnalysisSpanInfo:
    valid = _valid_contrast_mask(valid_mask, responses, tokenizer.eos_token_id)
    mask = torch.zeros_like(valid)
    indices = valid.nonzero().flatten()
    if indices.numel():
        end = indices[-1].item() + 1
        pieces = tokenizer.batch_decode([[token] for token in responses[:end].tolist()], skip_special_tokens=False)
        text = "".join(pieces)
        bounds = _analysis_bounds(text)
        if bounds:
            starts = list(accumulate(map(len, pieces), initial=0))
            lo, hi = (bisect_left(starts, offset) for offset in bounds)
            # A space attached to the closing delimiter belongs to that delimiter's token.
            if starts[hi] > bounds[1] and not text[starts[hi - 1] : bounds[1]].strip():
                hi -= 1
            mask[lo:hi] = valid[lo:hi]
    return AnalysisSpanInfo(mask, mask.any().item())
