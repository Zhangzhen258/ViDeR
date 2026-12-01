import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from .worker import RolloutBatch


def internvl_components(path, config):
    from transformers import GotOcr2ImageProcessor, InternVLProcessor, InternVLVideoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    checkpoint_class = get_class_from_dynamic_module(config.auto_map["AutoModel"], str(path), local_files_only=True)

    class InternVLForViDeR(checkpoint_class):
        def __init__(self, config):
            super().__init__(config, use_flash_attn=False)
            if not hasattr(self, "all_tied_weights_keys"):
                self.post_init()

    tokenizer = AutoTokenizer.from_pretrained(path, config=config, trust_remote_code=True, local_files_only=True)
    for name, token in (("context_image", "<IMG_CONTEXT>"), ("start_image", "<img>"), ("end_image", "</img>")):
        setattr(tokenizer, name + "_token", token)
        setattr(tokenizer, name + "_token_id", tokenizer.convert_tokens_to_ids(token))
    tokenizer.video_token = "<video>"
    template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' }}"
        "{% for p in m.content %}{{ '<IMG_CONTEXT>' if p.type == 'image' else p.text }}{% endfor %}"
        "{{ '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    size = config.force_image_size or config.vision_config.image_size
    processor = InternVLProcessor(
        image_processor=GotOcr2ImageProcessor(
            size={"height": size, "width": size},
            crop_to_patches=False,
            resample=3,
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225],
        ),
        video_processor=InternVLVideoProcessor(),
        tokenizer=tokenizer,
        chat_template=template,
        image_seq_length=int((size // config.vision_config.patch_size * config.downsample_ratio) ** 2),
    )
    return InternVLForViDeR, processor


def load_policy(path, device):
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if config.model_type == "internvl_chat":
        model_class, processor = internvl_components(path, config)
        backend = "eager"
    else:
        model_class = AutoModelForImageTextToText
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        backend = "sdpa"
    model = model_class.from_pretrained(
        path, config=config, dtype=torch.bfloat16, attn_implementation=backend, local_files_only=True
    ).to(device)
    if config.model_type == "internvl_chat":
        model.img_context_token_id = processor.tokenizer.context_image_token_id
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model.eval(), processor


def encode_prompt(model, processor, messages, image, max_prompt_tokens):
    family = model.config.model_type
    options = {"enable_thinking": False} if family in {"qwen3_5", "gemma4"} else {}
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
    options = {"add_special_tokens": False} if family == "gemma4" else {}
    encoded = dict(processor(text=[text], images=[image], return_tensors="pt", **options))
    encoded.pop("token_type_ids", None)
    if encoded["input_ids"].size(1) > max_prompt_tokens:
        raise ValueError(f"Prompt exceeds {max_prompt_tokens} tokens")
    return {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in encoded.items()}


def stop_tokens(model, tokenizer):
    decoder = model.language_model if model.config.model_type == "internvl_chat" else model
    stops = decoder.generation_config.eos_token_id
    tokens = stops if isinstance(stops, list) else [stops]
    return list(dict.fromkeys(t for t in [*tokens, tokenizer.eos_token_id] if t is not None))


@torch.no_grad()
def generate_response(model, inputs, tokenizer, limit, sample, temperature=1.0):
    options = dict(
        max_new_tokens=limit,
        do_sample=sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_tokens(model, tokenizer),
    )
    if sample:
        options.update(top_p=1.0, top_k=0, temperature=temperature)
    result = model.generate(**inputs, **options)[0]
    if model.config.model_type == "internvl_chat":
        return result
    return result[inputs["input_ids"].size(1) :]


def rollout_batch(model, inputs, responses, tokenizer, messages, image, row, uid, limit):
    prompt = inputs["input_ids"]
    width = max(response.numel() for response in responses)
    if width == 0:
        raise ValueError("The model produced an empty response group")
    sampled = torch.stack([F.pad(r, (0, width - r.numel()), value=tokenizer.pad_token_id) for r in responses])
    count = len(responses)
    lengths = torch.tensor([r.numel() for r in responses], device=prompt.device)
    response_mask = torch.arange(width, device=prompt.device) < lengths[:, None]
    ids = torch.cat([prompt.expand(count, -1), sampled], dim=1)
    mask = torch.cat([inputs["attention_mask"].expand(count, -1), response_mask.long()], dim=1)
    visual = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    if model.config.model_type == "qwen3_5":
        prompt_pos, _ = model.model.get_rope_index(
            input_ids=prompt,
            image_grid_thw=visual["image_grid_thw"],
            mm_token_type_ids=visual["mm_token_type_ids"],
            attention_mask=inputs["attention_mask"],
        )
        continuation = torch.arange(1, width + 1, device=prompt.device) + prompt_pos.max()
        positions = torch.cat([prompt_pos[:, 0], continuation.expand(3, -1)], -1).expand(count, -1, -1)
    else:
        positions = torch.arange(ids.size(1), device=prompt.device).expand(count, -1)
    eos = stop_tokens(model, tokenizer)
    return RolloutBatch(
        {
            "input_ids": ids,
            "responses": sampled,
            "attention_mask": mask,
            "response_mask": response_mask,
            "position_ids": positions,
        },
        {
            "uid": [uid] * count,
            "data_source": [row["data_source"]] * count,
            "extra_info": [row["extra_info"]] * count,
            "finish_reason": ["length" if r.numel() == limit and int(r[-1]) not in eos else "stop" for r in responses],
            "multi_modal_inputs": [visual] * count,
            "vider_source_mm": [{"image": [image]}] * count,
            "vider_messages": [messages] * count,
        },
    )
