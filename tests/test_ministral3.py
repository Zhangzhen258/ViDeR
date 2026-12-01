from types import SimpleNamespace

import pytest
import torch
from transformers import Ministral3Config, Mistral3Config, Mistral3ForConditionalGeneration, PixtralVisionConfig
from transformers.models.ministral3.modeling_ministral3 import Ministral3Attention

from vider.attention import AttentionProbe, attention_modules_for_layers, full_attention_layer_ids
from vider.ministral3 import blackout_tokens, vision_geometry
from vider.views import occlusion_view


def text_config():
    cfg = Ministral3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_dropout=0.0,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 2.0,
            "original_max_position_embeddings": 8,
            "llama_4_scaling_beta": 0.1,
        },
    )
    cfg._attn_implementation = "eager"
    return cfg


def test_probe_matches_decoder_including_long_position_scaling():
    torch.manual_seed(6)
    cfg = text_config()
    module = Ministral3Attention(cfg, layer_idx=0).eval()
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="mistral3", text_config=cfg)
    model.add_module("attention", module)
    assert full_attention_layer_ids(model.config) == [0, 1]
    modules = attention_modules_for_layers(model, [0])
    hidden = torch.randn(1, 7, 32)
    angle = torch.randn(1, 7, 4).repeat(1, 1, 2)
    rope = (angle.cos(), angle.sin())
    mask = torch.full((1, 1, 7, 7), float("-inf")).triu(1)
    positions = torch.arange(24, 31)[None]
    queries, vision = torch.tensor([4, 5]), torch.tensor([1, 2, 3])
    original = module.forward
    with torch.no_grad():
        expected, attn = module(hidden, rope, mask, position_ids=positions)
        with AttentionProbe(modules, queries, vision) as probe:
            actual, _ = module(hidden, rope, mask, position_ids=positions)
        assert torch.equal(actual, expected)
        torch.testing.assert_close(probe.aggregated(), attn[0, :, queries][:, :, vision].mean(0))
    assert module.forward == original
    cfg.sliding_window = 4
    with pytest.raises(RuntimeError, match="sliding-window"):
        full_attention_layer_ids(model.config)


def test_mask_preserves_nonselected_cells_padding_and_image_order():
    cfg = SimpleNamespace(vision_config=SimpleNamespace(patch_size=2), spatial_merge_size=2)
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(
            do_normalize=True,
            image_mean=[0.5, 0.4, 0.3],
            image_std=[0.5, 0.2, 0.1],
        )
    )
    pixels = torch.ones(2, 3, 8, 12)
    mm = {"pixel_values": pixels, "image_sizes": torch.tensor([[8, 12], [4, 8]])}
    assert vision_geometry(cfg, mm) == ([(2, 3), (1, 2)], 4)
    out = blackout_tokens(cfg, processor, mm, [4, 7])
    expected = pixels.clone()
    black = torch.tensor([-1.0, -2.0, -3.0])[:, None, None]
    expected[0, :, 4:8, 4:8] = black
    expected[1, :, :4, 4:8] = black
    torch.testing.assert_close(out["pixel_values"], expected)
    assert torch.equal(pixels, torch.ones_like(pixels))
    assert out["image_sizes"] is mm["image_sizes"]
    with pytest.raises(ValueError):
        blackout_tokens(cfg, processor, mm, [8])


def test_real_multimodal_model_occludes_expected_number_of_merged_cells():
    vision = PixtralVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        head_dim=8,
        patch_size=2,
        image_size=12,
    )
    cfg = Mistral3Config(
        text_config=text_config(),
        vision_config=vision,
        image_token_index=10,
        spatial_merge_size=2,
        vision_feature_layer=-1,
    )
    cfg._attn_implementation = "eager"
    model = Mistral3ForConditionalGeneration(cfg).eval()
    pixels = torch.ones(1, 3, 8, 12)
    ids = torch.tensor([[1, 10, 10, 10, 12, 10, 10, 10, 13, 4, 5, 6]])
    data = SimpleNamespace(
        batch={
            "input_ids": ids,
            "responses": ids[:, -2:],
            "attention_mask": torch.ones_like(ids),
            "position_ids": torch.arange(ids.shape[1])[None],
        },
        non_tensor_batch={"multi_modal_inputs": [{"pixel_values": pixels, "image_sizes": [[8, 12]]}]},
    )
    processor = SimpleNamespace(image_processor=SimpleNamespace(do_normalize=False))
    before = ids.clone()
    with torch.no_grad():
        weights, ok, view, reason = occlusion_view(model, processor, None, data, 0, 0.6, [0, 1])
    assert ok == 1 and reason == "ok"
    assert weights.shape == (2,) and torch.isfinite(weights).all() and weights.sum() > 0
    assert torch.equal(ids, before) and torch.equal(pixels, torch.ones_like(pixels))
    assert (view["pixel_values"] == 0).sum().item() == 4 * 4 * 4 * 3
