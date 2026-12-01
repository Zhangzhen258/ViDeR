from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from .answers import classify_answer, is_generation_length_truncated, resolve_option_set
from .config import DEFAULT_CONFIG
from .extraction import choice_answer_clean_gpqa, extract_capture_int_label, extract_math_answer
from .selection import (
    EXCLUDE,
    KEEP_VISUAL,
    answer_frequencies,
    row_action,
    select_in_order,
)
from .spans import locate_analysis_span
from .worker import RolloutBatch, measure_visual_scores, original_log_probs


def _task(source):
    if source in {"gpqa", "GPQA-TTT"}:
        return "gpqa"
    if source in {"math", "MATH-TTT", "AIME-TTT", "AMC-TTT", "data/AIME-TTT"}:
        return "math"
    if source in {"capture", "Capture-TTT", "CAPTURe", "CAPTURe-TTT"}:
        return "capture"
    raise ValueError(f"Unknown rollout answer format {source!r}")


@dataclass
class Vote:
    answer: str
    valid: bool
    action: str


def _screen(data, tokenizer, config):
    batch = data.batch
    meta = data.non_tensor_batch
    responses = batch["responses"].detach().cpu()
    response_mask = batch["attention_mask"][:, -responses.shape[1] :].detach().cpu().bool()
    score_mask = batch.get("response_mask", response_mask).detach().cpu().bool()
    lengths = response_mask.sum(dim=-1).tolist()
    token_rows = [row[:length].tolist() for row, length in zip(responses, lengths, strict=False)]
    texts = tokenizer.batch_decode(token_rows, skip_special_tokens=True)
    reasons = next(
        (meta[k] for k in ("finish_reason", "rollout_finish_reason", "generation_finish_reason") if k in meta), None
    )
    votes, spans = [], []
    for i, text in enumerate(texts):
        task = _task(meta["data_source"][i])
        info = meta["extra_info"][i] if "extra_info" in meta else None
        options = None
        if task == "gpqa":
            options = resolve_option_set(info, task=task)
            extracted = choice_answer_clean_gpqa(text, valid_labels=options.labels).upper()
        elif task == "capture":
            extracted = extract_capture_int_label(text)
        else:
            extracted = extract_math_answer(text)
        decision = classify_answer(
            raw_text=text,
            extracted=extracted,
            task=task,
            extra_info=info,
            option_set=options,
            require_answer_span=config.require_answer_span,
        )
        span = locate_analysis_span(responses[i], score_mask[i], tokenizer)
        spans.append(span)
        ok = span.hit and torch.isfinite(batch["old_log_probs"][i].detach().cpu()[span.mask]).any().item()
        truncated = is_generation_length_truncated(
            response_ids=token_rows[i],
            valid_length=lengths[i],
            max_length=responses.shape[1],
            eos_token_id=tokenizer.eos_token_id,
            finish_reason=reasons[i] if reasons is not None else None,
        )
        action, _ = row_action(answer_valid=decision.answer_valid, analysis_scoreable=ok, truncated=truncated)
        votes.append(Vote(decision.canonical_answer, decision.answer_valid, action))
    return votes, spans


@dataclass
class ViDeRUpdate:
    indices: list[int]
    rewards: torch.Tensor
    advantages: torch.Tensor
    response_mask: torch.Tensor
    token_level_scores: torch.Tensor
    update_mask: torch.Tensor
    old_log_probs: torch.Tensor
    vote_indices: list[int]

    def training_batch(self, data):
        selected = data.select_idxs(self.indices)
        selected.batch["old_log_probs"] = self.old_log_probs
        selected.batch["response_mask"] = self.response_mask
        selected.batch["advantages"] = self.advantages
        selected.batch["returns"] = self.advantages
        selected.batch["token_level_scores"] = self.token_level_scores
        selected.batch["token_level_rewards"] = self.token_level_scores
        selected.batch["update_mask"] = self.update_mask.float()
        return selected


def _group_rewards(votes, visual_scores, actions, config):
    answer_vote_shares = answer_frequencies([vote.answer for vote in votes], [vote.valid for vote in votes])
    if config.backfill:
        rows = select_in_order(actions, config.training_slots)
        rows += [-1] * (config.training_slots - len(rows))
    else:
        rows = list(range(config.training_slots))
    active = [i >= 0 and actions[i] != EXCLUDE for i in rows]
    has_visual_score = [i >= 0 and actions[i] == KEEP_VISUAL for i in rows]
    if sum(has_visual_score) < config.min_scoreable:
        return rows, [False] * len(rows), [0.0] * len(rows)
    rewards = [
        answer_vote_shares[i] * (1.0 + visual_scores[i]) if scored else 0.0
        for i, scored in zip(rows, has_visual_score, strict=True)
    ]
    return rows, active, rewards


def prepare_update(data, tokenizer, measure, config=DEFAULT_CONFIG):
    batch = data.batch
    count, width = batch["responses"].shape
    if not count or not width or count % config.votes_per_prompt:
        raise ValueError("Supply complete, nonempty prompt groups in generation order")
    for key in ("old_log_probs", "max_log_probs"):
        if key not in batch or batch[key].shape != (count, width):
            raise ValueError(f"Expected {key} aligned with every sampled response token")
    if "uid" in data.non_tensor_batch:
        uids = data.non_tensor_batch["uid"]
        if any(len(set(uids[i : i + config.votes_per_prompt])) != 1 for i in range(0, count, config.votes_per_prompt)):
            raise ValueError("Each group of votes must belong to one prompt")
    votes, spans = _screen(data, tokenizer, config)
    group_size = config.votes_per_prompt
    groups = range(0, count, group_size)
    visual_scores = [None] * count
    attempted = set()
    actions = [v.action for v in votes]
    while True:
        pending = []
        for offset in groups:
            group = actions[offset : offset + group_size]
            rows = select_in_order(group, config.training_slots) if config.backfill else range(config.training_slots)
            pending.extend(offset + i for i in rows if group[i] == KEEP_VISUAL and offset + i not in attempted)
        if not pending:
            break
        selected = data.select_idxs(pending)
        selected.non_tensor_batch["analysis_span"] = [spans[i] for i in pending]
        measured = list(measure(selected, config))
        if len(measured) != len(pending):
            raise ValueError("Every requested row must have one visual measurement")
        for index, score in zip(pending, measured, strict=False):
            attempted.add(index)
            if score is None:
                actions[index] = EXCLUDE
            elif isfinite(score) and 0 <= score <= 1:
                visual_scores[index] = float(score)
            else:
                raise ValueError(f"Invalid visual dependence score for rollout {index}")
    mask = batch.get("response_mask", batch["attention_mask"][:, -width:])
    indices, vote_indices, masks, rewards, advantages = [], [], [], [], []
    for offset in groups:
        rows, active, values = _group_rewards(
            votes[offset : offset + group_size],
            visual_scores[offset : offset + group_size],
            actions[offset : offset + group_size],
            config,
        )
        group = torch.tensor(values, dtype=torch.float32, device=mask.device)
        included = torch.tensor(active, dtype=torch.bool, device=mask.device)
        normalized = torch.zeros_like(group)
        kept = group[included]
        if kept.numel() > 1:
            normalized[included] = (kept - kept.mean()) / (kept.std() + 1e-6)
        elif kept.numel() == 1:
            normalized[included] = kept / (1.0 + 1e-6)
        vote_indices.extend(offset + i if i >= 0 else -1 for i in rows)
        used = set(rows)
        carrier = next((i for i in range(group_size) if i not in used), 0)
        indices.extend(offset + (i if i >= 0 else carrier) for i in rows)
        masks.extend(active)
        rewards.append(group)
        advantages.append(normalized)
    update_mask = torch.tensor(masks, dtype=torch.bool, device=mask.device)
    kept_mask = mask[indices].bool() & update_mask[:, None]
    scalar_rewards = torch.cat(rewards)
    token_rewards = torch.zeros_like(kept_mask, dtype=torch.float32)
    positions = torch.arange(width, device=mask.device).expand_as(kept_mask).masked_fill(~kept_mask, -1).amax(-1)
    nonempty = positions >= 0
    token_rewards[nonempty, positions[nonempty]] = scalar_rewards[nonempty]
    advantage = torch.cat(advantages)[:, None] * kept_mask
    return ViDeRUpdate(
        indices,
        scalar_rewards,
        advantage,
        kept_mask,
        token_rewards,
        update_mask,
        batch["old_log_probs"][indices].to(mask.device),
        vote_indices,
    )


@torch.no_grad()
def score_rollouts(model, processor, tokenizer, data, config=DEFAULT_CONFIG):
    if model.training:
        raise ValueError("Set the rollout policy to eval mode before measuring visual dependence")
    batch = dict(data.batch.items())
    if not {"old_log_probs", "max_log_probs"} <= batch.keys():
        batch.update(original_log_probs(model, data, config))
    local = RolloutBatch(batch, data.non_tensor_batch)

    def measure(rows, settings):
        return measure_visual_scores(model, processor, tokenizer, rows, settings)

    return prepare_update(local, tokenizer, measure, config)
