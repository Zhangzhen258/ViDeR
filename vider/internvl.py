from __future__ import annotations

import math

import torch


def vision_geometry(config, mm):
    pixels = mm.get("pixel_values")
    if not torch.is_tensor(pixels) or pixels.ndim != 4 or pixels.shape[1] != 3:
        raise RuntimeError("InternVL expects pixel_values [crops, 3, height, width]")
    if config.ps_version != "v2":
        raise RuntimeError("InternVL requires pixel shuffle v2")
    ratio = float(config.downsample_ratio)
    merge = round(1 / ratio) if ratio > 0 else 0
    if merge <= 0 or not math.isclose(ratio * merge, 1.0):
        raise RuntimeError("unsupported InternVL downsample ratio")
    cell = int(config.vision_config.patch_size) * merge
    n, _, height, width = pixels.shape
    if height != width or height % cell or not n:
        raise RuntimeError("InternVL crops must be square and divisible by the merged cell")
    return int(n), int(height // cell), int(width // cell), cell


def blackout_tokens(config, processor, mm, selected):
    n, rows, cols, cell = vision_geometry(config, mm)
    pixels = mm["pixel_values"].clone()
    image_processor = processor.image_processor
    if getattr(image_processor, "do_normalize", False):
        mean = torch.as_tensor(image_processor.image_mean, dtype=pixels.dtype, device=pixels.device)
        std = torch.as_tensor(image_processor.image_std, dtype=pixels.dtype, device=pixels.device)
        black = -mean / std
    else:
        black = pixels.new_zeros(3)
    for index in selected:
        index = int(index)
        if not 0 <= index < n * rows * cols:
            raise ValueError(f"InternVL visual token {index} outside processed crops")
        crop, local = divmod(index, rows * cols)
        row, col = divmod(local, cols)
        pixels[crop, :, row * cell : (row + 1) * cell, col * cell : (col + 1) * cell] = black[:, None, None]
    return {**mm, "pixel_values": pixels}
