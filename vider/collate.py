from __future__ import annotations

import torch
import torch.nn.functional as F


def collate_mistral3_inputs(rows, device):
    pixels = [image for row in rows for image in row["pixel_values"]]
    sizes = torch.cat([torch.as_tensor(row["image_sizes"]) for row in rows], dim=0)
    if not pixels or len(pixels) != len(sizes):
        raise ValueError("Mistral3 requires one image size per pixel tensor")
    height = max(p.shape[-2] for p in pixels)
    width = max(p.shape[-1] for p in pixels)
    padded = torch.stack([F.pad(p, (0, width - p.shape[-1], 0, height - p.shape[-2])) for p in pixels])
    return {"pixel_values": padded.to(device), "image_sizes": sizes.to(device)}


def collate_gemma4_inputs(rows, device, prompt_length, response_length):
    batch = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key == "mm_token_type_ids":
            if any(value.shape[-1] > prompt_length for value in values):
                raise ValueError("Gemma4 modality ids exceed the padded prompt length")
            values = [F.pad(value, (prompt_length - value.shape[-1], response_length)) for value in values]
        elif key in ("pixel_values", "image_position_ids"):
            patch_count = max(value.shape[1] for value in values)
            fill = -1 if key == "image_position_ids" else 0
            values = [F.pad(value, (0, 0, 0, patch_count - value.shape[1]), value=fill) for value in values]
        batch[key] = torch.cat(values, dim=0).to(device)
    return batch
