from __future__ import annotations

from typing import Sequence

import torch


def response_token_query_index(seq_len: int, response_length: int, response_offset: int) -> int:
    seq_len = int(seq_len)
    response_length = int(response_length)
    response_offset = int(response_offset)
    if response_length <= 0 or seq_len <= response_length:
        raise ValueError(f"bad lengths seq={seq_len} response={response_length}")
    if response_offset < 0 or response_offset >= response_length:
        raise ValueError(f"response offset {response_offset} outside [0, {response_length})")
    query = seq_len - response_length - 1 + response_offset
    if query < 0 or query >= seq_len - 1:
        raise ValueError(f"query {query} out of range for seq_len={seq_len} offset={response_offset}")
    return query


def select_top_ratio(importance: torch.Tensor, ratio: float) -> torch.Tensor:
    scores = importance.detach().float().view(-1)
    n = int(scores.numel())
    if n == 0:
        return torch.zeros(0, dtype=torch.long)
    ratio = float(ratio)
    if ratio <= 0.0:
        return torch.zeros(0, dtype=torch.long)
    k = int(round(ratio * n))
    if k < 1:
        k = 1
    k = min(k, n)
    order = sorted(range(n), key=lambda i: (-float(scores[i].item()), i))
    chosen = order[:k]
    return torch.tensor(sorted(chosen), dtype=torch.long)


def analysis_importance(attention: torch.Tensor) -> torch.Tensor:
    return attention.detach().float().sum(dim=0)


def region_weights(
    attention: torch.Tensor,
    query_offsets: Sequence[int],
    response_length: int,
    region: torch.Tensor,
) -> torch.Tensor:
    length = int(response_length)
    weights = torch.zeros(length, dtype=torch.float32)
    if attention.numel() == 0 or region.numel() == 0:
        return weights
    region = region.to(dtype=torch.long, device=attention.device)
    mass = attention.detach().float().index_select(1, region).sum(dim=1)
    for row, offset in enumerate(query_offsets):
        offset = int(offset)
        if offset < 0 or offset >= length:
            raise ValueError(f"analysis offset {offset} outside response length {length}")
        weights[offset] = float(mass[row].item())
    return weights.detach()
