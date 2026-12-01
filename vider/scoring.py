from __future__ import annotations

from .spans import _valid_contrast_mask, locate_analysis_span


def visual_dependence_score(
    old_log_probs,
    masked_log_probs,
    max_log_probs,
    response_mask,
    *,
    token_weights,
    responses=None,
    eos_token_id=None,
    pad_token_id=None,
    tokenizer=None,
    analysis_span=None,
    weight_delta=1e-6,
) -> float | None:
    original = old_log_probs.float().reshape(-1)
    occluded = masked_log_probs.float().reshape(-1)
    top_choice = max_log_probs.float().reshape(-1)
    region_attention = token_weights.float().reshape(-1)
    if any(t.numel() != original.numel() for t in (occluded, top_choice, region_attention, response_mask)):
        raise ValueError("Log probabilities, attention weights and response mask must align")
    valid = _valid_contrast_mask(response_mask, responses, eos_token_id, pad_token_id)
    span = analysis_span
    if span is None:
        span = locate_analysis_span(responses, valid, tokenizer)
    if not span.hit:
        return None
    reasoning = valid & span.mask.bool().reshape(-1)
    if not reasoning.any():
        return None

    log_prob_drop = (original - occluded).clamp_min(0.0)
    confidence_anchor = (original - top_choice).clamp_max(0.0).exp()
    token_scores = confidence_anchor * (log_prob_drop / (1.0 + log_prob_drop))

    weights = region_attention.masked_fill(~reasoning, 0.0)
    total_attention = weights.sum()
    if total_attention <= 1e-8:
        return 0.0
    return ((weights * token_scores).sum() / (total_attention + weight_delta)).item()