from __future__ import annotations

import torch


def vision_geometry(config, mm):
    pixels, positions = mm.get("pixel_values"), mm.get("image_position_ids")
    patch = int(config.vision_config.patch_size)
    pool = int(config.vision_config.pooling_kernel_size)
    if (
        not torch.is_tensor(pixels)
        or pixels.ndim != 3
        or pixels.shape[-1] != 3 * patch * patch
        or not torch.is_tensor(positions)
        or positions.shape != (*pixels.shape[:2], 2)
        or pool <= 0
    ):
        raise RuntimeError("invalid Gemma4 patch pixels or image_position_ids")
    maps, counts = [], []
    for image_positions in positions:
        valid = (image_positions >= 0).all(-1)
        xy = image_positions[valid].long()
        if not len(xy):
            raise RuntimeError("Gemma4 image has no real patches")
        width, height = (xy.max(0).values + 1).tolist()
        if width % pool or height % pool or len(xy) != width * height:
            raise RuntimeError("Gemma4 patch grid is incomplete or not pool-aligned")
        cell = xy[:, 0] // pool + (width // pool) * (xy[:, 1] // pool)
        n = width * height // (pool * pool)
        if not torch.equal(torch.bincount(cell, minlength=n), cell.new_full((n,), pool * pool)):
            raise RuntimeError("Incomplete Gemma4 pooled patch cells")
        mapping = image_positions.new_full((len(image_positions),), -1)
        mapping[valid] = cell
        maps.append(mapping)
        counts.append(n)
    return maps, counts


def blackout_tokens(config, processor, mm, selected):
    maps, counts = vision_geometry(config, mm)
    pixels = mm["pixel_values"].clone()
    selected = torch.as_tensor(selected, dtype=torch.long, device=pixels.device).reshape(-1)
    if ((selected < 0) | (selected >= sum(counts))).any():
        raise ValueError("Gemma4 visual token outside processed images")
    image_processor = processor.image_processor
    black = pixels.new_zeros(3)
    if getattr(image_processor, "do_normalize", False):
        mean = torch.as_tensor(image_processor.image_mean, dtype=pixels.dtype, device=pixels.device)
        std = torch.as_tensor(image_processor.image_std, dtype=pixels.dtype, device=pixels.device)
        black = (black - mean) / std
    black = black.repeat(pixels.shape[-1] // 3)
    offset = 0
    for image, (mapping, count) in enumerate(zip(maps, counts, strict=False)):
        cells = mapping.to(pixels.device)
        hit = (cells >= 0) & torch.isin(cells + offset, selected)
        pixels[image, hit] = black
        offset += count
    return {**mm, "pixel_values": pixels}
