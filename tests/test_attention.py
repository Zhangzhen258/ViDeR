from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen3Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

from vider.attention import AttentionProbe, chunked_vision_attention, softmax_query_rows, vision_slice


@pytest.mark.parametrize(
    "config_class,attention_class",
    [
        (Qwen2Config, Qwen2Attention),
        (Qwen3Config, Qwen3Attention),
        (Qwen3_5TextConfig, Qwen3_5Attention),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_probe_reuses_projections_and_matches_layer_average(config_class, attention_class, dtype):
    torch.manual_seed(8)
    config = config_class(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention"] * 3,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    modules = [attention_class(config, layer_idx=i).to(dtype).eval() for i in range(3)]
    hidden = torch.randn(1, 11, 32, dtype=dtype)
    angle = torch.randn(1, 11, 4, dtype=dtype).repeat(1, 1, 2)
    rope = (angle.cos(), angle.sin())
    mask = torch.full((1, 1, 11, 11), float("-inf"), dtype=dtype).triu(1)
    queries, vision = torch.tensor([4, 6, 9]), torch.tensor([1, 2, 3])
    calls = []
    handles = []
    for i, module in enumerate(modules):
        for name in ("q_proj", "k_proj"):
            handles.append(
                getattr(module, name).register_forward_hook(lambda _m, _a, _o, label=(i, name): calls.append(label))
            )
    try:
        with torch.no_grad():
            expected = [module(hidden, rope, mask) for module in modules]
            calls.clear()
            original_forwards = [module.forward for module in modules]
            with AttentionProbe(modules, queries, vision) as probe:
                actual = [module(hidden, rope, mask) for module in modules]
            assert len(calls) == 2 * len(modules)
            assert len(set(calls)) == len(calls)
            for (out, _), (reference, _) in zip(actual, expected, strict=False):
                torch.testing.assert_close(out, reference, rtol=0, atol=0)
            maps = [vision_slice(attention.float()[:, :, queries], vision) for _, attention in expected]
            tolerance = 2e-3 if dtype == torch.bfloat16 else 1e-6
            torch.testing.assert_close(probe.aggregated(), torch.stack(maps).mean(0), atol=tolerance, rtol=tolerance)
            assert [module.forward for module in modules] == original_forwards
            for module in modules:
                if hasattr(module, "q_norm"):
                    assert not module.q_norm._forward_hooks
                    assert not module.k_norm._forward_hooks
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("mask_kind", ["causal", "padding", "additive"])
def test_chunked_scores_keep_full_key_normalization(mask_kind):
    torch.manual_seed(11)
    query = torch.randn(1, 4, 17, 8)
    key = torch.randn(1, 2, 17, 8)
    module = SimpleNamespace(num_key_value_groups=2, scaling=8**-0.5)
    indices, vision = torch.tensor([3, 5, 8, 10, 13, 16]), torch.tensor([1, 2, 4])
    padding = torch.ones(1, 17)
    padding[:, 0] = 0
    mask = None
    if mask_kind == "padding":
        mask = padding
    elif mask_kind == "additive":
        mask = torch.full((1, 1, 17, 17), float("-inf")).triu(1)
        mask[:, :, :, 0] = float("-inf")
    reference = vision_slice(softmax_query_rows(module, query, key, mask, indices, module.scaling), vision)
    actual = chunked_vision_attention(module, query, key, mask, indices, vision, chunk_size=2)
    torch.testing.assert_close(actual, reference, atol=1e-7, rtol=1e-6)


def test_probe_removes_capture_hooks_when_forward_raises():
    config = Qwen3Config(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    module = Qwen3Attention(config, layer_idx=0)

    def fail(*args, **kwargs):
        raise RuntimeError("forward failed")

    module.forward = fail
    with (
        pytest.raises(RuntimeError, match="forward failed"),
        AttentionProbe([module], torch.tensor([2]), torch.tensor([1])),
    ):
        module(torch.zeros(1, 3, 32), (None, None), None)
    assert module.forward is fail
    assert not module.q_norm._forward_hooks
    assert not module.k_norm._forward_hooks
