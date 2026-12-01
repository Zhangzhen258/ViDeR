from __future__ import annotations

import torch


def vision_geometry(config, mm):
    pixels = mm.get("pixel_values")
    if not torch.is_tensor(pixels) or pixels.ndim != 4 or pixels.shape[1] != 3:
        raise RuntimeError("Ministral3 expects pixel_values [images, 3, height, width]")
    sizes = torch.as_tensor(mm.get("image_sizes", []), dtype=torch.long).reshape(-1, 2)
    if not len(sizes) or len(sizes) != len(pixels):
        raise RuntimeError("Expected one size per Ministral3 image")
    patch = int(config.vision_config.patch_size)
    cell = patch * int(config.spatial_merge_size)
    if patch <= 0 or cell <= 0:
        raise RuntimeError("invalid Ministral3 patch/merge size")
    grids = []
    for height, width in sizes.tolist():
        if (
            height < cell
            or width < cell
            or height % patch
            or width % patch
            or height > pixels.shape[-2]
            or width > pixels.shape[-1]
        ):
            raise RuntimeError("invalid Ministral3 image size or padded pixel layout")
        grids.append((height // cell, width // cell))
    return grids, cell


def blackout_tokens(config, processor, mm, selected):
    grids, cell = vision_geometry(config, mm)
    pixels = mm["pixel_values"].clone()
    image_processor = processor.image_processor
    if getattr(image_processor, "do_normalize", False):
        mean = torch.as_tensor(image_processor.image_mean, dtype=pixels.dtype, device=pixels.device)
        std = torch.as_tensor(image_processor.image_std, dtype=pixels.dtype, device=pixels.device)
        black = -mean / std
    else:
        black = pixels.new_zeros(3)
    total = sum(rows * cols for rows, cols in grids)
    for index in selected:
        index = int(index)
        if not 0 <= index < total:
            raise ValueError(f"Ministral3 visual token {index} outside processed images")
        local = index
        for image, (rows, cols) in enumerate(grids):
            if local < rows * cols:
                row, col = divmod(local, cols)
                pixels[image, :, row * cell : (row + 1) * cell, col * cell : (col + 1) * cell] = black[:, None, None]
                break
            local -= rows * cols
    return {**mm, "pixel_values": pixels}
