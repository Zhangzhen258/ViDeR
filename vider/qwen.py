from __future__ import annotations

from typing import Sequence

import numpy as np


def merged_grid_shape(grid_thw, merge_size: int) -> tuple[int, int, int]:
    vals = [int(x) for x in list(grid_thw)]
    if len(vals) != 3:
        raise ValueError(f"image_grid_thw must have 3 ints, got {vals}")
    t, h, w = vals
    merge = int(merge_size)
    if merge <= 0 or h % merge or w % merge:
        raise ValueError(f"grid {(t, h, w)} is not divisible by merge {merge}")
    if t <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"invalid grid {(t, h, w)}")
    return t, h // merge, w // merge


def n_vision_tokens(grid_thw, merge_size: int) -> int:
    t, mh, mw = merged_grid_shape(grid_thw, merge_size)
    return int(t * mh * mw)


def merged_cell_box(
    index: int,
    *,
    grid_h: int,
    grid_w: int,
    patch_size: int,
    merge_size: int,
) -> tuple[int, int, int, int]:
    merge = int(merge_size)
    patch = int(patch_size)
    mw = int(grid_w) // merge
    mh = int(grid_h) // merge
    n = mh * mw
    index = int(index)
    if index < 0 or index >= n:
        raise ValueError(f"merged index {index} outside [0, {n})")
    row, col = divmod(index, mw)
    cell = merge * patch
    x0 = col * cell
    y0 = row * cell
    return x0, y0, x0 + cell, y0 + cell


def blackout_merged_cells(
    image,
    grid_thw,
    selected: Sequence[int],
    *,
    patch_size: int,
    merge_size: int,
):
    from PIL import Image

    t, grid_h, grid_w = [int(x) for x in list(grid_thw)]
    if t != 1:
        raise RuntimeError(f"ViDeR v1 only masks a single temporal slice, got t={t}")
    patch = int(patch_size)
    width = grid_w * patch
    height = grid_h * patch
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    resized = image.convert("RGB").resize((width, height), Image.BICUBIC)
    arr = np.array(resized, copy=True)
    for index in selected:
        x0, y0, x1, y1 = merged_cell_box(
            int(index),
            grid_h=grid_h,
            grid_w=grid_w,
            patch_size=patch,
            merge_size=merge_size,
        )
        arr[y0:y1, x0:x1] = 0
    return Image.fromarray(arr)
