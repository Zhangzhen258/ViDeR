from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from .config import DEFAULT_CONFIG
from .scoring import visual_dependence_score
from .spans import locate_analysis_span
from .views import _forward_inputs, occlusion_view


@dataclass
class RolloutBatch:
    batch: Mapping[str, torch.Tensor]
    non_tensor_batch: Mapping[str, Sequence]

    def select_idxs(self, indices):
        return RolloutBatch(
            {key: value[indices] for key, value in self.batch.items()},
            {key: [values[i] for i in indices] for key, values in self.non_tensor_batch.items()},
        )


def response_log_probs(model, data, index, visual_inputs, temperature):
    batch = data.batch
    responses = batch["responses"][index : index + 1]
    length = responses.size(1)
    row = {key: batch[key][index : index + 1] for key in ("input_ids", "attention_mask")}
    if not torch.equal(row["input_ids"][:, -length:], responses):
        raise ValueError("Teacher forcing requires the sampled response at the end of the input sequence")
    positions = batch["position_ids"][index : index + 1]
    if positions.ndim == 3:
        positions = positions.transpose(0, 1)
    architecture = model.config.model_type
    inputs = _forward_inputs(
        row,
        visual_inputs,
        positions,
        internvl=architecture == "internvl_chat",
        ministral=architecture == "mistral3",
        gemma4=architecture == "gemma4",
        response_length=length,
    )
    device = row["input_ids"].device
    precision = (
        torch.autocast(device.type, torch.bfloat16)
        if architecture in {"internvl_chat", "mistral3", "gemma4"}
        else nullcontext()
    )
    with precision:
        output = model(**inputs)
    logits = output.logits[0, -length - 1 : -1].float() / temperature
    norm = torch.logsumexp(logits, dim=-1)
    sampled = logits.gather(-1, responses[0, :, None]).squeeze(-1)
    return sampled - norm, logits.amax(-1) - norm


def _teacher_force(model, data, index, visual_inputs, temperature):
    sampled, maximum = response_log_probs(model, data, index, visual_inputs, temperature)
    return sampled.detach().cpu(), maximum.detach().cpu()


@torch.no_grad()
def original_log_probs(model, data, config=DEFAULT_CONFIG):
    images = data.non_tensor_batch["multi_modal_inputs"]
    if len(images) != data.batch["responses"].shape[0] or not len(images):
        raise ValueError("Supply one set of visual inputs for every row in a nonempty rollout batch")
    sampled, maxima = [], []
    for index, image in enumerate(images):
        log_probs, max_log_probs = _teacher_force(model, data, index, image, config.temperature)
        sampled.append(log_probs)
        maxima.append(max_log_probs)
    return {"old_log_probs": torch.stack(sampled), "max_log_probs": torch.stack(maxima)}


@torch.no_grad()
def measure_visual_scores(model, processor, tokenizer, data, config=DEFAULT_CONFIG):
    batch = data.batch
    response_width = batch["responses"].shape[1]
    attention_mask = batch["attention_mask"][:, -response_width:].detach().cpu().bool()
    score_mask = batch.get("response_mask", attention_mask).detach().cpu().bool()
    spans = data.non_tensor_batch.get("analysis_span")
    measurements = []
    for index, response in enumerate(batch["responses"].detach().cpu()):
        span = spans[index] if spans is not None else locate_analysis_span(response, score_mask[index], tokenizer)
        view_span = span
        if not torch.equal(score_mask[index], attention_mask[index]):
            view_span = locate_analysis_span(response, attention_mask[index], tokenizer)
        region_attention, has_occlusion, occluded_inputs, _ = occlusion_view(
            model,
            processor,
            tokenizer,
            data,
            index,
            config.occlusion_ratio,
            view_span.mask.nonzero().flatten().tolist(),
        )
        masked_log_probs, _ = _teacher_force(model, data, index, occluded_inputs, config.temperature)
        if not has_occlusion:
            measurements.append(None)
            continue
        score = visual_dependence_score(
            batch["old_log_probs"][index].detach().cpu(),
            masked_log_probs,
            batch["max_log_probs"][index].detach().cpu(),
            score_mask[index],
            responses=response,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            analysis_span=span,
            token_weights=region_attention,
            weight_delta=config.weight_delta,
        )
        measurements.append(score)
    return measurements
