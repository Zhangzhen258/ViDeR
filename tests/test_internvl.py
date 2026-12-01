from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen3Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from vider.attention import AttentionProbe, attention_modules_for_layers, full_attention_layer_ids
from vider.internvl import blackout_tokens, vision_geometry
from vider.views import _forward_inputs


@pytest.mark.parametrize("config_class,attention_class", [(Qwen2Config, Qwen2Attention), (Qwen3Config, Qwen3Attention)])
def test_probe_matches_eager_and_restores_forward(config_class, attention_class):
    torch.manual_seed(4)
    cfg = config_class(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=1,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "eager"
    module = attention_class(cfg, layer_idx=0).eval()
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="internvl_chat", llm_config=cfg)
    model.add_module("attention", module)
    layers = full_attention_layer_ids(model.config)
    assert layers == [0]
    modules = attention_modules_for_layers(model, layers)
    hidden = torch.randn(1, 7, 32)
    angle = torch.randn(1, 7, 4).repeat(1, 1, 2)
    rope = (angle.cos(), angle.sin())
    mask = torch.full((1, 1, 7, 7), float("-inf")).triu(1)
    queries, vision = torch.tensor([4, 5]), torch.tensor([1, 2, 3])
    orig = module.forward
    with torch.no_grad():
        expected, attn = module(hidden, rope, mask)
        with AttentionProbe(modules, queries, vision) as probe:
            actual, _ = module(hidden, rope, mask)
        assert torch.equal(actual, expected)
        target = attn[0, :, queries][:, :, vision].mean(0)
        torch.testing.assert_close(probe.aggregated(), target, atol=1e-6, rtol=1e-5)
    assert module.forward == orig
    with pytest.raises(RuntimeError, match="test exception"), AttentionProbe(modules, queries, vision):
        raise RuntimeError("test exception")
    assert module.forward == orig


def test_qwen2_sliding_attention_is_rejected():
    cfg = Qwen2Config(num_hidden_layers=2, use_sliding_window=True, max_window_layers=1)
    with pytest.raises(RuntimeError, match="sliding-window"):
        full_attention_layer_ids(SimpleNamespace(model_type="internvl_chat", llm_config=cfg))


def test_occlusion_preserves_other_cells_and_crop_order():
    cfg = SimpleNamespace(ps_version="v2", downsample_ratio=0.5, vision_config=SimpleNamespace(patch_size=2))
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(do_normalize=True, image_mean=[0.5, 0.4, 0.3], image_std=[0.5, 0.2, 0.1])
    )
    pixels = torch.ones(2, 3, 8, 8)
    mm = {"pixel_values": pixels, "num_patches": torch.tensor([2])}
    assert vision_geometry(cfg, mm) == (2, 2, 2, 4)
    out = blackout_tokens(cfg, processor, mm, [1, 6])
    expected = pixels.clone()
    black = torch.tensor([-1.0, -2.0, -3.0])[:, None, None]
    expected[0, :, :4, 4:] = black
    expected[1, :, 4:, :4] = black
    torch.testing.assert_close(out["pixel_values"], expected)
    assert torch.equal(pixels, torch.ones_like(pixels))
    assert out["num_patches"] is mm["num_patches"]
    with pytest.raises(ValueError):
        blackout_tokens(cfg, processor, mm, [8])
    cfg.ps_version = "v1"
    with pytest.raises(RuntimeError, match="pixel shuffle v2"):
        vision_geometry(cfg, mm)


def test_internvl_forward_filters_processor_metadata_and_adds_flags():
    row = {"input_ids": torch.ones(1, 5, dtype=torch.long), "attention_mask": torch.ones(1, 5)}
    mm = {"pixel_values": torch.ones(2, 3, 8, 8), "num_patches": torch.tensor([2])}
    inputs = _forward_inputs(row, mm, torch.arange(5)[None], internvl=True)
    assert "num_patches" not in inputs
    assert torch.equal(inputs["image_flags"], torch.ones(2, dtype=torch.long))
