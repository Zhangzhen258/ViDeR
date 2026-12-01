from types import SimpleNamespace

import pytest
import torch

from vider import RolloutBatch, ViDeRConfig, prepare_update, score_rollouts
from vider.regions import region_weights, select_top_ratio
from vider.scoring import visual_dependence_score
from vider.spans import AnalysisSpanInfo, locate_analysis_span


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2
    pieces = {
        20: "<analysis>",
        21: "red",
        22: "blue",
        23: "</analysis>",
        24: "<answer>",
        25: "A",
        26: "B",
        27: "</answer>",
        28: "Z",
    }

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.pieces.get(int(i), "") for i in ids)

    def batch_decode(self, rows, skip_special_tokens=False):
        return [self.decode(row, skip_special_tokens) for row in rows]


def make_rollouts():
    responses = torch.tensor(
        [
            [20, 21, 23, 24, 25, 27],
            [26, 0, 0, 0, 0, 0],
            [20, 22, 23, 24, 25, 27],
            [20, 22, 23, 24, 26, 27],
        ]
    )
    prompt = torch.tensor([[1, 10, 10, 10, 12, 10, 10, 10, 13]]).repeat(4, 1)
    ids = torch.cat([prompt, responses], dim=1)
    info = {"choice_labels": ["A", "B"], "choices": ["left", "right"]}
    return RolloutBatch(
        {
            "input_ids": ids,
            "responses": responses,
            "attention_mask": (ids != 0).long(),
            "position_ids": torch.arange(ids.shape[1])[None].expand_as(ids),
            "old_log_probs": torch.full(responses.shape, -2.0),
            "max_log_probs": torch.full(responses.shape, -1.0),
        },
        {
            "data_source": ["GPQA-TTT"] * 4,
            "extra_info": [info] * 4,
            "uid": ["prompt"] * 4,
            "row_number": list(range(4)),
            "finish_reason": ["stop"] * 4,
        },
    )


def test_votes_include_unselected_responses():
    data = make_rollouts()
    calls = []

    def measure(rows, _):
        calls.extend(rows.non_tensor_batch["row_number"])
        return [0.2, 0.6]

    cfg = ViDeRConfig(votes_per_prompt=4, training_slots=2, backfill=True)
    update = prepare_update(data, Tokenizer(), measure, cfg)
    assert calls == update.indices == [0, 2]
    torch.testing.assert_close(update.rewards, torch.tensor([0.6, 0.8]))
    expected = (update.rewards - update.rewards.mean()) / (update.rewards.std() + 1e-6)
    torch.testing.assert_close(update.advantages[:, 0], expected)
    selected = update.training_batch(data)
    assert selected.non_tensor_batch["row_number"] == update.indices
    torch.testing.assert_close(selected.batch["token_level_scores"].sum(-1), update.rewards)
    assert torch.equal(selected.batch["input_ids"], data.batch["input_ids"][update.indices])
    assert "advantages" not in data.batch


@pytest.mark.parametrize("backfill", [True, False])
def test_failed_measurement_and_group_guard(backfill):
    data = make_rollouts()
    calls = []

    def measure(rows, _):
        ids = rows.non_tensor_batch["row_number"]
        calls.append(ids)
        return [None if i == 0 else 0.0 for i in ids]

    cfg = ViDeRConfig(votes_per_prompt=4, training_slots=2, backfill=backfill)
    update = prepare_update(data, Tokenizer(), measure, cfg)
    if backfill:
        assert calls == [[0, 2], [3]] and update.indices == [2, 3]
        assert update.update_mask.all() and update.rewards.tolist() == [0.5, 0.5]
    else:
        assert calls == [[0]] and update.indices == [0, 1]
        assert not update.update_mask.any() and not update.response_mask.any()


def test_anchored_attention_weighted_score():
    weights = torch.tensor([0.25, 0.75, 0.0, 0.0])
    region = select_top_ratio(torch.tensor([1.0, 2.0, 0.0]), 0.6)
    assert region.tolist() == [0, 1]
    attention = torch.tensor([[0.1, 0.15, 0.02], [0.4, 0.35, 0.01]])
    torch.testing.assert_close(region_weights(attention, [0, 1], 4, region), weights)
    original = torch.tensor([-1.0, -2.0, -1.0, -2.0])
    masked = torch.tensor([-2.0, -5.0, -0.5, -2.0])
    maximum = torch.tensor([-1.0, -1.0, -1.0, -1.0])
    keep = torch.tensor([True, True, False, False])
    span = AnalysisSpanInfo(keep, True)
    result = visual_dependence_score(original, masked, maximum, keep, analysis_span=span, token_weights=weights)
    expected = (0.25 * 0.5 + 0.75 * torch.exp(torch.tensor(-1)) * 0.75) / (1 + 1e-6)
    assert result == pytest.approx(expected.item())
    for reasoning_weight in (0.0, 1e-9):
        region_attention = torch.tensor([reasoning_weight, 0.0, 1.0, 1.0])
        score = visual_dependence_score(
            original, masked, maximum, keep, analysis_span=span, token_weights=region_attention
        )
        assert score == 0.0


def test_end_to_end_with_randomly_initialized_ministral():
    from copy import deepcopy

    from transformers import Mistral3Config, Mistral3ForConditionalGeneration
    from transformers.models.ministral3.configuration_ministral3 import Ministral3Config
    from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig

    text = Ministral3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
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
    vision = PixtralVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        head_dim=8,
        patch_size=2,
        image_size=12,
    )
    config = Mistral3Config(
        text_config=text, vision_config=vision, image_token_index=10, spatial_merge_size=2, vision_feature_layer=-1
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Mistral3ForConditionalGeneration(config).eval()
    data = make_rollouts().select_idxs([0, 2, 1, 3])
    del data.batch["old_log_probs"], data.batch["max_log_probs"]
    image = {"pixel_values": torch.ones(1, 3, 8, 12), "image_sizes": [[8, 12]]}
    data.non_tensor_batch["multi_modal_inputs"] = [image] * 4
    processor = SimpleNamespace(image_processor=SimpleNamespace(do_normalize=False))
    update = score_rollouts(model, processor, Tokenizer(), data, ViDeRConfig(votes_per_prompt=4, training_slots=2))
    assert update.indices == [0, 1]
    assert torch.isfinite(update.old_log_probs).all()
    assert torch.all((update.rewards >= 0.5) & (update.rewards <= 1.0))
    assert torch.all(image["pixel_values"] == 1)
    from vider.benchmark import grpo_step

    training = update.training_batch(data)
    training.batch["advantages"][0] = training.batch["response_mask"][0].float()
    training.batch["advantages"][1] = -training.batch["response_mask"][1].float()
    reference = deepcopy(model).requires_grad_(False)
    before = model.lm_head.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    assert grpo_step(model, reference, optimizer, [training], {"clip_ratio": 0.2, "kl_coefficient": 0.001})
    assert not torch.equal(model.lm_head.weight, before)


@pytest.mark.parametrize(
    "source,text,expected",
    [
        ("math", r"Reasoning. \boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        ("capture", r"Reasoning. \boxed{12.0}", "12"),
        ("capture", "12.5", ""),
        ("gpqa", "It follows. <answer>B</answer>", "B"),
    ],
)
def test_vote_extraction(source, text, expected):
    from vider.extraction import choice_answer_clean_gpqa, extract_capture_int_label, extract_math_answer

    extract = {"math": extract_math_answer, "capture": extract_capture_int_label, "gpqa": choice_answer_clean_gpqa}
    assert extract[source](text) == expected


def test_qwen_merged_cells_occlude_only_selected_pixels():
    import numpy as np
    from PIL import Image

    from vider.qwen import blackout_merged_cells

    original = np.full((4, 8, 3), 255, dtype=np.uint8)
    masked = np.asarray(blackout_merged_cells(Image.fromarray(original), [1, 4, 8], [1, 4], patch_size=1, merge_size=2))
    expected = original.copy()
    expected[0:2, 2:4] = 0
    expected[2:4, 0:2] = 0
    np.testing.assert_array_equal(masked, expected)


def test_main_config_matches_the_package_defaults():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "configs" / "ViDeR.yaml"
    assert ViDeRConfig.from_yaml(source) == ViDeRConfig()
    assert ViDeRConfig().backfill is False


def test_padding_uses_an_excluded_rollout_and_has_no_loss_tokens():
    data = make_rollouts()
    config = ViDeRConfig(votes_per_prompt=4, training_slots=3, min_scoreable=1, backfill=True)

    def measure(rows, _):
        return [0.0 if i == 0 else None for i in rows.non_tensor_batch["row_number"]]

    update = prepare_update(data, Tokenizer(), measure, config)
    assert update.vote_indices == [0, -1, -1]
    assert update.indices == [0, 1, 1]
    assert update.update_mask.tolist() == [True, False, False]
    assert not update.response_mask[1:].any()
    assert not update.advantages[1:].any()


@pytest.mark.parametrize(
    "pieces,expected",
    [
        (["<ana", "lysis>", "red", "</ana", "lysis>"], [2]),
        (["<analysis>", "red", "<answer>", "B"], [1]),
        (["<analysis>", "</analysis>"], []),
        (["<analysis>", "red", " </analysis>"], [1]),
        (["red", "\nFinal answer: B"], [0]),
        (["red", r"\boxed{\frac{1}{2}}"], [0]),
        (["red", "blue"], []),
    ],
)
def test_analysis_token_boundaries(pieces, expected):
    tokenizer = Tokenizer()
    tokenizer.pieces = dict(enumerate(pieces, start=10))
    ids = torch.arange(10, 10 + len(pieces))
    span = locate_analysis_span(ids, torch.ones_like(ids), tokenizer)
    assert span.hit == bool(expected)
    assert span.mask.nonzero().flatten().tolist() == expected


def test_analysis_mask_excludes_eos_and_masked_tokens():
    ids = torch.tensor([20, 21, 2, 22, 21, 23, 0])
    valid = torch.tensor([1, 1, 1, 0, 1, 1, 0])
    span = locate_analysis_span(ids, valid, Tokenizer())
    assert span.mask.nonzero().flatten().tolist() == [1, 4]


def test_prompt_options_and_canonical_votes():
    from vider.schema import resolve_mcq_schema

    info = {"prompt": "Question?\n(a) left.\nB:\nright\nA) duplicate"}
    assert resolve_mcq_schema(info) == (["A", "B"], ["left", "right"])
    data = make_rollouts()
    data.non_tensor_batch["extra_info"] = [info] * 4
    tokenizer = Tokenizer()
    tokenizer.pieces = {**tokenizer.pieces, 29: "left"}
    data.batch["responses"][0, 4] = 29
    config = ViDeRConfig(votes_per_prompt=4, training_slots=2, backfill=True)
    update = prepare_update(data, tokenizer, lambda rows, _: [0.0] * len(rows.batch["responses"]), config)
    torch.testing.assert_close(update.rewards, torch.tensor([0.5, 0.5]))
