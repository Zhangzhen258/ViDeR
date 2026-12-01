import io
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from .extraction import _parse_capture_number, choice_answer_clean_gpqa
from .schema import resolve_mcq_schema


def read_split(directory, split, expected_rows=None):
    path = directory / f"{split}.parquet"
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows == 0:
        raise ValueError(f"Empty benchmark split: {path}")
    if expected_rows is not None and parquet.metadata.num_rows != expected_rows:
        raise ValueError(f"{path} must contain {expected_rows} rows, found {parquet.metadata.num_rows}")
    columns = ["prompt", "images", "data_source", "extra_info"]
    if split == "test":
        columns.append("reward_model")
    missing = set(columns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return parquet.metadata.num_rows, parquet.iter_batches(batch_size=16, columns=columns)


def metadata(value):
    return json.loads(value) if isinstance(value, str) else value or {}


def read_image(images, directory, image_root):
    if len(images) != 1:
        raise ValueError("Each benchmark example must contain one image")
    source = images[0]
    if isinstance(source, dict):
        if source.get("bytes") is not None:
            with Image.open(io.BytesIO(source["bytes"])) as image:
                return image.convert("RGB")
        source = source.get("path") or source["image"]
    path = Path(source.removeprefix("file://"))
    candidates = [directory / path]
    if image_root is not None:
        if not path.is_absolute():
            candidates.append(image_root / path)
        elif "datasets" in path.parts:
            candidates.append(image_root.joinpath(*path.parts[path.parts.index("datasets") + 1 :]))
    for candidate in candidates:
        if candidate.is_file():
            with Image.open(candidate) as image:
                return image.convert("RGB")
    raise FileNotFoundError(f"Cannot locate benchmark image {source}. Checked {candidates}")


def chat_messages(prompt):
    messages = []
    for turn in prompt:
        content = turn["content"]
        if isinstance(content, str):
            content = [
                {"type": "image"} if part == "<image>" else {"type": "text", "text": part}
                for part in re.split("(<image>)", content)
                if part
            ]
        messages.append({"role": turn["role"], "content": content})
    return messages


def evaluation_score(dataset, text, row):
    label = row["reward_model"]["ground_truth"]
    if dataset == "capture":
        predicted, target = _parse_capture_number(text), _parse_capture_number(label)
        if target is None:
            raise ValueError(f"Invalid CAPTURe reference count {label!r}")
        if predicted is None:
            return 0.0
        scale = abs(predicted) + abs(target)
        return 1 - abs(predicted - target) / scale if scale else 1.0
    schema = resolve_mcq_schema(metadata(row["extra_info"]))
    answer = choice_answer_clean_gpqa(text, valid_labels=schema[0] if schema else None)
    return float(bool(answer) and answer.strip().upper() == str(label).strip().upper())
