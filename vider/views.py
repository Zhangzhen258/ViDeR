from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from .attention import AttentionProbe, attention_modules_for_layers, full_attention_layer_ids
from .collate import collate_gemma4_inputs, collate_mistral3_inputs
from .qwen import blackout_merged_cells, n_vision_tokens
from .regions import analysis_importance, region_weights, response_token_query_index, select_top_ratio


def _as_triple(grid) -> list[int]:
    if torch.is_tensor(grid):
        grid = grid.detach().cpu().reshape(-1)
        return [int(x) for x in grid.tolist()]
    return [int(x) for x in list(grid)]


def _vision_positions(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    ids = input_ids.view(-1)
    return (ids == int(image_token_id)).nonzero(as_tuple=False).view(-1)


def _forward_inputs(
    row_batch, mm: dict, position_ids: torch.Tensor, *, internvl=False, ministral=False, gemma4=False, response_length=0
) -> dict:
    device = row_batch["input_ids"].device
    inputs = {
        "input_ids": row_batch["input_ids"],
        "attention_mask": row_batch["attention_mask"],
        "position_ids": position_ids,
        "use_cache": False,
    }
    if ministral:
        inputs.update(collate_mistral3_inputs([mm], device))
        return inputs
    if gemma4:
        inputs.update(
            collate_gemma4_inputs([mm], device, row_batch["input_ids"].shape[1] - response_length, response_length)
        )
        return inputs
    for key, value in mm.items():
        if key == "mm_token_type_ids":
            continue
        if internvl and key not in ("pixel_values", "image_flags"):
            continue
        if torch.is_tensor(value):
            inputs[key] = value.to(device)
    if internvl and "image_flags" not in inputs:
        inputs["image_flags"] = torch.ones(inputs["pixel_values"].size(0), dtype=torch.long, device=device)
    return inputs


def _as_messages(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    return value


def _reencode(processor, messages, image, original_grid) -> dict:
    text = processor.apply_chat_template(
        _as_messages(messages), add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    encoded = processor(text=[text], images=[image], return_tensors="pt")
    new_grid = encoded.get("image_grid_thw")
    if new_grid is None or _as_triple(new_grid) != _as_triple(original_grid):
        raise RuntimeError(
            "occluded image changed image_grid_thw "
            f"{_as_triple(original_grid)} -> {None if new_grid is None else _as_triple(new_grid)}"
        )
    encoded.pop("input_ids", None)
    encoded.pop("attention_mask", None)
    return {k: v for k, v in encoded.items()}


def occlusion_view(model, processor, tokenizer, data, index, occ_ratio, offsets):
    responses = data.batch["responses"]
    response = responses[index]
    response_length = int(response.shape[0])
    input_ids = data.batch["input_ids"][index : index + 1]
    attention_mask = data.batch["attention_mask"][index : index + 1]
    seq_len = int(input_ids.shape[1])
    weights = torch.zeros(response_length, dtype=torch.float32)
    mm = data.non_tensor_batch["multi_modal_inputs"][index]
    config = model.config
    internvl = getattr(config, "model_type", None) == "internvl_chat"
    ministral = getattr(config, "model_type", None) == "mistral3"
    gemma4 = getattr(config, "model_type", None) == "gemma4"
    required = "pixel_values" if internvl or ministral or gemma4 else "image_grid_thw"
    if not isinstance(mm, dict) or required not in mm:
        return weights, 0.0, mm if isinstance(mm, dict) else {}, "no_vision"

    if internvl:
        from .internvl import blackout_tokens, vision_geometry

        crops, rows, cols, _cell = vision_geometry(config, mm)
        expected = crops * rows * cols
        image_token_id = int(tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"))
    elif ministral:
        from .ministral3 import blackout_tokens, vision_geometry

        grids, _cell = vision_geometry(config, mm)
        expected = sum(rows * cols for rows, cols in grids)
        image_token_id = int(config.image_token_index)
    elif gemma4:
        from .gemma4 import blackout_tokens, vision_geometry

        _maps, counts = vision_geometry(config, mm)
        expected = sum(counts)
        image_token_id = int(config.image_token_id)
    else:
        image_token_id = int(config.image_token_id)
        grid = _as_triple(mm["image_grid_thw"])
        vision_cfg = getattr(config, "vision_config", None)
        patch = int(vision_cfg.patch_size)
        merge = int(vision_cfg.spatial_merge_size)
        expected = n_vision_tokens(grid, merge)
    vision_index = _vision_positions(input_ids[0], image_token_id)
    if int(vision_index.numel()) != expected:
        raise RuntimeError(f"vision token count {int(vision_index.numel())} != merged grid {expected}")

    reason = "ok" if offsets else "no_analysis"
    query_list = []
    try:
        query_list = [response_token_query_index(seq_len, response_length, offset) for offset in offsets]
    except ValueError:
        reason = "align_fail"

    probe_context = nullcontext()
    if reason == "ok":
        layer_ids = full_attention_layer_ids(config)
        modules = attention_modules_for_layers(model, layer_ids)
        query_index = torch.tensor(query_list, dtype=torch.long, device=input_ids.device)
        vision_pos = vision_index.to(input_ids.device)
        probe_context = AttentionProbe(modules, query_index, vision_pos)
    position_ids = data.batch["position_ids"][index : index + 1]
    if position_ids.dim() == 3:
        position_ids = position_ids.transpose(0, 1)

    row = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    fwd = _forward_inputs(
        row, mm, position_ids, internvl=internvl, ministral=ministral, gemma4=gemma4, response_length=response_length
    )
    precision = (
        torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16)
        if internvl or ministral or gemma4
        else nullcontext()
    )
    with precision, probe_context as probe:
        model(**fwd)
    if reason != "ok":
        return weights, 0.0, dict(mm), reason
    attention = probe.aggregated()
    if attention.shape != (len(offsets), expected):
        raise RuntimeError(f"attention slice {tuple(attention.shape)} != [{len(offsets)}, {expected}]")
    region = select_top_ratio(analysis_importance(attention), occ_ratio)
    weights = region_weights(attention, offsets, response_length, region)
    if internvl or ministral or gemma4:
        return weights, 1.0, blackout_tokens(config, processor, mm, region.tolist()), "ok"

    source = data.non_tensor_batch.get("vider_source_mm")
    messages = data.non_tensor_batch.get("vider_messages")
    if source is None or messages is None:
        raise RuntimeError("Qwen occlusion requires the original image and chat messages")
    images = source[index].get("image") if isinstance(source[index], dict) else None
    if not images:
        raise RuntimeError("source row has no image")
    if len(images) != 1:
        raise RuntimeError(f"ViDeR expects one image per row, got {len(images)}")
    masked = blackout_merged_cells(
        images[0],
        grid,
        [int(x) for x in region.tolist()],
        patch_size=patch,
        merge_size=merge,
    )
    occ = _reencode(processor, messages[index], masked, mm["image_grid_thw"])
    if "mm_token_type_ids" in mm:
        occ["mm_token_type_ids"] = mm["mm_token_type_ids"]
    old_pixels = mm.get("pixel_values")
    new_pixels = occ.get("pixel_values")
    if (
        torch.is_tensor(old_pixels)
        and torch.is_tensor(new_pixels)
        and tuple(old_pixels.shape) != tuple(new_pixels.shape)
    ):
        raise RuntimeError(
            f"occluded pixel_values shape {tuple(new_pixels.shape)} != original {tuple(old_pixels.shape)}"
        )
    return weights, 1.0, occ, "ok"
