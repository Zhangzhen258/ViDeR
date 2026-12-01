import math
from copy import deepcopy

import torch
from transformers import get_cosine_schedule_with_warmup

from .benchmark_data import chat_messages, evaluation_score, metadata, read_image, read_split
from .benchmark_models import encode_prompt, generate_response, load_policy, rollout_batch
from .trainer import score_rollouts
from .worker import response_log_probs


def prepare_prompt(model, processor, row, directory, image_root, settings):
    image = read_image(row["images"], directory, image_root)
    messages = chat_messages(row["prompt"])
    inputs = encode_prompt(model, processor, messages, image, settings["max_prompt_tokens"])
    return messages, image, inputs


@torch.no_grad()
def sample_group(model, processor, row, directory, image_root, uid, settings, config):
    messages, image, inputs = prepare_prompt(model, processor, row, directory, image_root, settings)
    limit = settings["max_new_tokens"]
    responses = [
        generate_response(model, inputs, processor.tokenizer, limit, sample=True, temperature=config.temperature)
        for _ in range(config.votes_per_prompt)
    ]
    batch = rollout_batch(model, inputs, responses, processor.tokenizer, messages, image, row, uid, limit)
    update = score_rollouts(model, processor, processor.tokenizer, batch, config)
    return update.training_batch(batch)


def grpo_step(model, reference, optimizer, groups, settings, temperature=1.0):
    count = sum(int(group.batch["response_mask"].sum()) for group in groups)
    if count == 0:
        return False
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for group in groups:
        for index, visual in enumerate(group.non_tensor_batch["multi_modal_inputs"]):
            mask = group.batch["response_mask"][index].bool()
            if not mask.any():
                continue
            with torch.no_grad():
                ref, _ = response_log_probs(reference, group, index, visual, temperature)
            current, _ = response_log_probs(model, group, index, visual, temperature)
            current, ref = current[mask], ref[mask]
            old = group.batch["old_log_probs"][index][mask]
            advantage = group.batch["advantages"][index][mask]
            ratio = (current - old).clamp(-20, 20).exp()
            clip = settings["clip_ratio"]
            loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - clip, 1 + clip))
            loss = torch.where(advantage < 0, torch.minimum(loss, -3 * advantage), loss)
            log_ratio = ref - current
            kl = (log_ratio.exp() - log_ratio - 1).clamp(-10, 10)
            ((loss + settings["kl_coefficient"] * kl).sum() / count).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    model.eval()
    return True


def adapt(model, processor, train_rows, directory, image_root, settings, config, minibatch, report):
    reference = deepcopy(model).requires_grad_(False).eval()
    for name, parameter in model.named_parameters():
        if set(name.split(".")) & {"vision_model", "vision_tower", "visual", "audio_tower"}:
            parameter.requires_grad_(False)
        elif parameter.requires_grad:
            parameter.data = parameter.data.float()
    if model.supports_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=settings["learning_rate"])
    batch_size = settings["prompts_per_batch"]
    steps = settings["epochs"] * sum(
        math.ceil(min(batch_size, len(train_rows) - i) / minibatch) for i in range(0, len(train_rows), batch_size)
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * steps), steps)
    generator = torch.Generator().manual_seed(settings["seed"])
    for epoch in range(settings["epochs"]):
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        for start in range(0, len(order), batch_size):
            with torch.autocast(model.device.type, dtype=torch.bfloat16):
                groups = [
                    sample_group(model, processor, train_rows[i], directory, image_root, i, settings, config)
                    for i in order[start : start + batch_size]
                ]
            for offset in range(0, len(groups), minibatch):
                with torch.autocast(model.device.type, dtype=torch.bfloat16, cache_enabled=False):
                    if grpo_step(
                        model, reference, optimizer, groups[offset : offset + minibatch], settings, config.temperature
                    ):
                        scheduler.step()
            report(f"Epoch {epoch + 1}/{settings['epochs']}, prompts {start + len(groups)}/{len(order)}")


def run_benchmark(model_path, directory, dataset, image_root, settings, config, minibatch, report):
    _, train_batches = read_split(directory, "train", settings["train_examples"])
    train_rows = [row for batch in train_batches for row in batch.to_pylist()]
    for row in train_rows:
        row["extra_info"] = metadata(row["extra_info"])
    expected, test_batches = read_split(directory, "test")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Running the benchmark requires a CUDA GPU with bfloat16 support")
    torch.manual_seed(settings["seed"])
    model, processor = load_policy(model_path, torch.device("cuda"))
    adapt(model, processor, train_rows, directory, image_root, settings, config, minibatch, report)
    torch.cuda.empty_cache()
    total, count = 0.0, 0
    model.eval()
    with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16):
        for batch in test_batches:
            for row in batch.to_pylist():
                _, _, inputs = prepare_prompt(model, processor, row, directory, image_root, settings)
                response = generate_response(
                    model, inputs, processor.tokenizer, settings["max_new_tokens"], sample=False
                )
                text = processor.tokenizer.decode(response, skip_special_tokens=True)
                total += evaluation_score(dataset, text, row)
                count += 1
    if count != expected:
        raise ValueError(f"Expected {expected} test examples, evaluated {count}")
    return total / count, count
