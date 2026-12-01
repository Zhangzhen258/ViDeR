from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def full_attention_layer_ids(config) -> list[int]:
    text = getattr(config, "text_config", None)
    if getattr(config, "model_type", None) == "gemma4":
        types = list(getattr(text, "layer_types", None) or [])
        if not types or any(kind not in ("full_attention", "sliding_attention") for kind in types):
            raise RuntimeError("unsupported Gemma4 attention layer types")
        ids = [i for i, kind in enumerate(types) if kind == "full_attention"]
        if not ids:
            raise RuntimeError("Gemma4 has no full_attention layers")
        return ids
    if getattr(config, "model_type", None) == "mistral3":
        if getattr(text, "model_type", None) != "ministral3":
            raise RuntimeError("Mistral3 probe requires a Ministral3 decoder")
        if getattr(text, "sliding_window", None) is not None:
            raise RuntimeError("Ministral3 sliding-window attention is unsupported")
        return list(range(int(text.num_hidden_layers)))
    if getattr(config, "model_type", None) == "internvl_chat":
        text = config.llm_config
        if getattr(text, "model_type", None) not in ("qwen2", "qwen3"):
            raise RuntimeError("InternVL probe requires a Qwen2 or Qwen3 decoder")
        if getattr(text, "use_sliding_window", False):
            raise RuntimeError("InternVL sliding-window attention is unsupported")
        types = getattr(text, "layer_types", None)
        if types and any(kind != "full_attention" for kind in types):
            raise RuntimeError("InternVL requires all-full-attention decoder layers")
        return list(range(int(text.num_hidden_layers)))
    types = list(getattr(config, "layer_types", None) or [])
    if not types and text is not None:
        types = list(getattr(text, "layer_types", None) or [])
    if not types:
        raise RuntimeError("Missing full-attention layer configuration")
    ids = [i for i, kind in enumerate(types) if kind == "full_attention"]
    if not ids:
        raise RuntimeError("config lists no full_attention layers")
    linear = [i for i, kind in enumerate(types) if kind == "linear_attention"]
    if not linear and len(types) > len(ids):
        raise RuntimeError("layer_types is neither full_attention nor linear_attention")
    return ids


def _index_query_mask(attention_mask: torch.Tensor, query_index: torch.Tensor, seq_len: int) -> torch.Tensor:
    query_len = int(attention_mask.size(-2))
    if query_len == 1:
        raise RuntimeError("Expected a separate mask row for each query")
    if query_len != int(seq_len):
        raise RuntimeError(f"mask query length {query_len} != sequence {seq_len}")
    return attention_mask.index_select(-2, query_index.to(attention_mask.device))


def _padding_keep(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask != 0


def _causal_additive_rows(
    query_index: torch.Tensor,
    seq_len: int,
    *,
    batch: int,
    device: torch.device,
    padding: torch.Tensor | None,
) -> torch.Tensor:
    q = query_index.to(device=device, dtype=torch.long).view(-1)
    keys = torch.arange(int(seq_len), device=device)
    visible = keys.view(1, -1) <= q.view(-1, 1)
    visible = visible.unsqueeze(0).expand(int(batch), -1, -1)
    if padding is not None:
        keep = _padding_keep(padding).to(device=device)
        if keep.dim() != 2 or int(keep.size(-1)) != int(seq_len):
            raise RuntimeError(
                f"padding mask must be [batch, sequence], got {tuple(padding.shape)} for sequence {seq_len}"
            )
        if int(keep.size(0)) == 1 and int(batch) > 1:
            keep = keep.expand(int(batch), -1)
        if int(keep.size(0)) != int(batch):
            raise RuntimeError(f"padding batch {int(keep.size(0))} != query batch {batch}")
        visible = visible & keep.unsqueeze(1)
    out = torch.zeros(int(batch), 1, int(q.numel()), int(seq_len), dtype=torch.float32, device=device)
    return out.masked_fill(~visible.unsqueeze(1), torch.finfo(torch.float32).min)


def additive_query_mask(
    attention_mask: torch.Tensor | None,
    query_index: torch.Tensor,
    seq_len: int,
    *,
    batch: int,
    device: torch.device,
) -> torch.Tensor:
    if attention_mask is None:
        return _causal_additive_rows(query_index, seq_len, batch=batch, device=device, padding=None)
    if attention_mask.dim() == 4:
        rows = _index_query_mask(attention_mask, query_index, seq_len)
        if rows.dtype == torch.bool:
            return torch.zeros_like(rows, dtype=torch.float32).masked_fill(~rows, torch.finfo(torch.float32).min)
        return rows
    if attention_mask.dim() == 2:
        return _causal_additive_rows(
            query_index,
            seq_len,
            batch=int(attention_mask.size(0)),
            device=attention_mask.device,
            padding=attention_mask,
        )
    raise RuntimeError(f"attention mask must be 4D additive or 2D padding, got {tuple(attention_mask.shape)}")


def softmax_query_rows(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: torch.Tensor,
    query_index: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    from transformers.models.qwen3_5.modeling_qwen3_5 import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups)
    return _softmax_with_repeated_keys(query, key_states, attention_mask, query_index, scaling)


def _softmax_with_repeated_keys(query, key_states, attention_mask, query_index, scaling):
    q_rows = query.index_select(2, query_index.to(query.device))
    attn = torch.matmul(q_rows, key_states.transpose(2, 3)) * float(scaling)
    attn = attn + additive_query_mask(
        attention_mask,
        query_index,
        seq_len=int(query.size(2)),
        batch=int(query.size(0)),
        device=query.device,
    )
    return F.softmax(attn, dim=-1, dtype=torch.float32)


def chunked_vision_attention(module, query, key, attention_mask, query_index, vision_index, chunk_size=128):
    from transformers.models.qwen3_5.modeling_qwen3_5 import repeat_kv

    if int(chunk_size) < 1 or query_index.numel() == 0:
        raise ValueError("attention probe requires positive chunk size and nonempty queries")
    key_states = repeat_kv(key, module.num_key_value_groups)
    slices = []
    for indices in query_index.split(int(chunk_size)):
        probs = _softmax_with_repeated_keys(query, key_states, attention_mask, indices, float(module.scaling))
        slices.append(vision_slice(probs, vision_index))
        del probs
    return torch.cat(slices, dim=0)


def vision_slice(probs: torch.Tensor, vision_index: torch.Tensor) -> torch.Tensor:
    if vision_index.numel() == 0:
        raise RuntimeError("response has no vision keys")
    taken = probs.index_select(-1, vision_index.to(probs.device))
    if taken.size(0) != 1:
        raise RuntimeError("ViDeR probe expects one sequence at a time")
    return taken[0].mean(dim=0)


class AttentionProbe:
    def __init__(self, modules: Sequence, query_index: torch.Tensor, vision_index: torch.Tensor):
        self.modules = list(modules)
        self.query_index = query_index
        self.vision_index = vision_index
        self._slice_sum = None
        self._slice_count = 0
        self._orig = []

    def _wrap(self, module):
        if module.__class__.__name__ == "Gemma4TextAttention":
            self._wrap_gemma4(module)
            return
        orig = module.forward

        def wrapped(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
            if past_key_values is not None:
                raise RuntimeError("Attention probe requires an empty cache")
            name = module.__class__.__name__
            if name == "Qwen2Attention":
                from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

                q_source, k_source = module.q_proj, module.k_proj
            elif name == "Qwen3Attention":
                from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

                q_source, k_source = module.q_norm, module.k_norm
            elif name == "Qwen3_5Attention":
                from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

                q_source, k_source = module.q_norm, module.k_norm
            elif name == "Ministral3Attention":
                from transformers.models.ministral3.modeling_ministral3 import apply_rotary_pos_emb

                q_source, k_source = module.q_proj, module.k_proj
            else:
                raise RuntimeError(f"unsupported probe module {name}")
            captured = {}

            def capture_query(_module, _args, output):
                captured["query"] = output.detach()

            def capture_key(_module, _args, output):
                captured["key"] = output.detach()

            handles = [q_source.register_forward_hook(capture_query), k_source.register_forward_hook(capture_key)]
            try:
                out = orig(
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    past_key_values=None,
                    **kwargs,
                )
            finally:
                for handle in handles:
                    handle.remove()
            if "query" not in captured or "key" not in captured:
                raise RuntimeError("Missing query or key projection")
            shape = (*hidden_states.shape[:-1], -1, module.head_dim)
            query = captured.pop("query").reshape(shape).transpose(1, 2)
            key = captured.pop("key").reshape(shape).transpose(1, 2)
            with torch.no_grad():
                query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
                if name == "Ministral3Attention":
                    from transformers.models.ministral3.modeling_ministral3 import get_llama_4_attn_scale

                    rope = module.config.rope_parameters
                    query = query * get_llama_4_attn_scale(
                        kwargs["position_ids"],
                        rope["llama_4_scaling_beta"],
                        rope["original_max_position_embeddings"],
                    ).to(query.dtype)
                layer_slice = chunked_vision_attention(
                    module, query, key, attention_mask, self.query_index, self.vision_index
                ).float()
                if self._slice_sum is None:
                    self._slice_sum = layer_slice
                else:
                    self._slice_sum.add_(layer_slice)
                self._slice_count += 1
            del query, key
            return out

        module.forward = wrapped
        self._orig.append((module, orig))

    def _wrap_gemma4(self, module):
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        orig = module.forward

        def wrapped(
            hidden_states, position_embeddings, attention_mask, shared_kv_states, past_key_values=None, **kwargs
        ):
            if past_key_values is not None:
                raise RuntimeError("Attention probe requires an empty cache")
            captured = {}

            def capture(name):
                def hook(_module, _args, output):
                    captured[name] = output.detach()

                return hook

            handles = [module.q_norm.register_forward_hook(capture("query"))]
            if not module.is_kv_shared_layer:
                handles.append(module.k_norm.register_forward_hook(capture("key")))
            try:
                out = orig(
                    hidden_states, position_embeddings, attention_mask, shared_kv_states, past_key_values=None, **kwargs
                )
            finally:
                for handle in handles:
                    handle.remove()
            with torch.no_grad():
                query = apply_rotary_pos_emb(captured["query"], *position_embeddings, unsqueeze_dim=2).transpose(1, 2)
                if module.is_kv_shared_layer:
                    key = shared_kv_states[module.layer_type][0].detach().to(query.device)
                else:
                    key = apply_rotary_pos_emb(captured["key"], *position_embeddings, unsqueeze_dim=2).transpose(1, 2)
                layer_slice = chunked_vision_attention(
                    module, query, key, attention_mask, self.query_index, self.vision_index
                ).float()
                if self._slice_sum is None:
                    self._slice_sum = layer_slice
                else:
                    self._slice_sum.add_(layer_slice)
                self._slice_count += 1
            return out

        module.forward = wrapped
        self._orig.append((module, orig))

    def __enter__(self):
        for module in self.modules:
            self._wrap(module)
        return self

    def __exit__(self, exc_type, exc, tb):
        for module, orig in self._orig:
            module.forward = orig
        self._orig.clear()
        return False

    def aggregated(self) -> torch.Tensor:
        if self._slice_count != len(self.modules) or self._slice_sum is None:
            raise RuntimeError(
                "missing attention from a selected full-attention layer "
                f"({self._slice_count}/{len(self.modules)})"
            )
        return (self._slice_sum / self._slice_count).cpu()


def attention_modules_for_layers(model, layer_ids: Sequence[int]):
    internvl = getattr(model.config, "model_type", None) == "internvl_chat"
    if internvl:
        class_name = {"qwen2": "Qwen2Attention", "qwen3": "Qwen3Attention"}[model.config.llm_config.model_type]
    elif getattr(model.config, "model_type", None) == "mistral3":
        class_name = "Ministral3Attention"
    elif getattr(model.config, "model_type", None) == "gemma4":
        class_name = "Gemma4TextAttention"
    else:
        class_name = "Qwen3_5Attention"
    by_idx = {}
    for module in model.modules():
        if module.__class__.__name__ != class_name:
            continue
        idx = getattr(module, "layer_idx", None)
        if idx is None:
            raise RuntimeError(f"{class_name} is missing layer_idx")
        by_idx[int(idx)] = module
    missing = [i for i in layer_ids if int(i) not in by_idx]
    if missing:
        raise RuntimeError(f"full_attention layers {missing} are not {class_name} modules")
    return [by_idx[int(i)] for i in layer_ids]
