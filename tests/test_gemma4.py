from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig, Gemma4VisionConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextAttention,
    Gemma4TextRotaryEmbedding,
    Gemma4VisionPooler,
)

from vider.attention import AttentionProbe, attention_modules_for_layers, full_attention_layer_ids, vision_slice
from vider.gemma4 import blackout_tokens, vision_geometry
from vider.views import occlusion_view


def text_config():
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=64,
        sliding_window=4,
    )
    cfg._attn_implementation = "eager"
    return cfg


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_probe_matches_native_partial_rope_and_shared_kv(dtype, backend):
    torch.manual_seed(6)
    cfg = text_config()
    modules = [Gemma4TextAttention(cfg, i).to(dtype).eval() for i in (1, 3)]
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="gemma4", text_config=cfg)
    model.layers = torch.nn.ModuleList(modules)
    assert full_attention_layer_ids(model.config) == [1, 3]
    assert attention_modules_for_layers(model, [1, 3]) == modules
    hidden = [torch.randn(1, 9, 32, dtype=dtype) for _ in modules]
    rope = Gemma4TextRotaryEmbedding(cfg)(hidden[0], torch.arange(9)[None], layer_type="full_attention")
    mask = torch.full((1, 1, 9, 9), float("-inf"), dtype=dtype).triu(1)
    query, vision = torch.tensor([5, 7]), torch.tensor([1, 2, 3])
    with torch.no_grad():
        shared = {}
        expected = [module(value, rope, mask, shared) for module, value in zip(modules, hidden, strict=False)]
        maps = [vision_slice(attention[:, :, query].float(), vision) for _, attention in expected]
        cfg._attn_implementation = backend
        actual_mask = torch.isfinite(mask) if backend == "sdpa" else mask
        shared = {}
        unwrapped = [module(value, rope, actual_mask, shared) for module, value in zip(modules, hidden, strict=False)]
        shared = {}
        with AttentionProbe(modules, query, vision) as probe:
            actual = [module(value, rope, actual_mask, shared) for module, value in zip(modules, hidden, strict=False)]
        tolerance = 3e-3 if dtype == torch.bfloat16 else 1e-6
        torch.testing.assert_close(probe.aggregated(), torch.stack(maps).mean(0), atol=tolerance, rtol=tolerance)
        for (output, _), (reference, _) in zip(actual, unwrapped, strict=False):
            torch.testing.assert_close(output, reference, atol=0, rtol=0)
    for module in modules:
        assert not module.q_norm._forward_hooks
        if not module.is_kv_shared_layer:
            assert not module.k_norm._forward_hooks


def image_inputs():
    y, x = torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij")
    positions = torch.cat([torch.stack([x, y], -1).reshape(-1, 2), torch.full((12, 2), -1)])[None]
    return {"pixel_values": torch.ones(1, 36, 12), "image_position_ids": positions}


def test_mask_follows_native_pooler_and_preserves_padding_metadata():
    cfg = SimpleNamespace(vision_config=SimpleNamespace(patch_size=2, pooling_kernel_size=2))
    mm = image_inputs()
    maps, counts = vision_geometry(cfg, mm)
    assert counts == [6]
    processor = SimpleNamespace(image_processor=SimpleNamespace(do_normalize=False))
    view = blackout_tokens(cfg, processor, mm, [1, 4])
    pooler = Gemma4VisionPooler(SimpleNamespace(hidden_size=1))
    labels = maps[0].clamp(min=0).float()[None, :, None]
    pooled, mask = pooler(labels, mm["image_position_ids"], maps[0][None] < 0, 9)
    torch.testing.assert_close(pooled[mask].flatten(), torch.arange(6, dtype=torch.float32))
    assert (view["pixel_values"] == 0).sum() == 2 * 4 * 12
    assert torch.equal(view["pixel_values"][0, -12:], mm["pixel_values"][0, -12:])
    assert view["image_position_ids"] is mm["image_position_ids"]
    assert torch.equal(mm["pixel_values"], torch.ones_like(mm["pixel_values"]))
    with pytest.raises(ValueError, match="outside"):
        blackout_tokens(cfg, processor, mm, [6])


def test_real_multimodal_model_builds_sixty_percent_occlusion():
    vision = Gemma4VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=2,
        pooling_kernel_size=2,
        position_embedding_size=32,
    )
    cfg = Gemma4Config(text_config=text_config(), vision_config=vision, image_token_id=10)
    cfg._attn_implementation = "sdpa"
    model = Gemma4ForConditionalGeneration(cfg).eval()
    ids = torch.tensor([[1, 10, 10, 10, 10, 10, 10, 4, 5, 6, 7, 8]])
    mm = {**image_inputs(), "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 1, 1, 0, 0, 0]])}
    data = SimpleNamespace(
        batch={
            "input_ids": ids,
            "responses": ids[:, -2:],
            "attention_mask": torch.ones_like(ids),
            "position_ids": torch.arange(ids.shape[1])[None],
        },
        non_tensor_batch={"multi_modal_inputs": [mm]},
    )
    processor = SimpleNamespace(image_processor=SimpleNamespace(do_normalize=False))
    with torch.no_grad():
        weights, ok, view, reason = occlusion_view(model, processor, None, data, 0, 0.6, [0, 1])
    assert ok == 1 and reason == "ok"
    assert weights.shape == (2,) and torch.isfinite(weights).all() and weights.sum() > 0
    assert (view["pixel_values"] == 0).sum() == 4 * 4 * 12
