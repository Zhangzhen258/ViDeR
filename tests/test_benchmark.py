import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from run import run_dataset
from vider.benchmark_data import evaluation_score, read_split
from vider.config import ViDeRConfig


def test_split_lengths_and_training_columns(tmp_path):
    row = {
        "prompt": [],
        "images": [],
        "extra_info": "{}",
        "data_source": "GPQA-TTT",
        "reward_model": {"ground_truth": "A"},
    }
    for split, n in [("train", 2), ("test", 3)]:
        pq.write_table(pa.Table.from_pylist([row] * n), tmp_path / f"{split}.parquet")
    n, train = read_split(tmp_path, "train", 2)
    assert n == 2 and "reward_model" not in next(train).schema.names
    n, test = read_split(tmp_path, "test")
    assert n == 3 and "reward_model" in next(test).schema.names


def test_benchmark_metrics():
    mcq = {
        "extra_info": {"choice_labels": ["A", "B"], "choices": ["red", "blue"]},
        "reward_model": {"ground_truth": "B"},
    }
    assert evaluation_score("ai2d", r"Therefore \boxed{B}.", mcq) == 1
    assert evaluation_score("capture", r"\boxed{10}", {"reward_model": {"ground_truth": "15"}}) == pytest.approx(0.8)
    assert evaluation_score("capture", "unknown", {"reward_model": {"ground_truth": "15"}}) == 0


@pytest.mark.parametrize("succeeds", [True, False])
def test_run_records_only_final_scores(tmp_path, monkeypatch, succeeds):
    def benchmark(*args):
        if not succeeds:
            raise ValueError("test failure")
        return 0.75, 4

    monkeypatch.setattr("vider.benchmark.run_benchmark", benchmark)
    options = SimpleNamespace(output=tmp_path, data_root=tmp_path, image_root=None, model="InternVL3-1B")
    args = (options, "seed", {"seed": 0}, ViDeRConfig(), tmp_path)
    if succeeds:
        run_dataset(*args)
    else:
        with pytest.raises(ValueError, match="test failure"):
            run_dataset(*args)
    (manifest,) = tmp_path.glob("*/result.json")
    record = json.loads(manifest.read_text())
    assert record["method"] == "ViDeR"
    assert record["status"] == ("complete" if succeeds else "failed")
    assert record["results"][0]["score"] == (0.75 if succeeds else None)
    assert record["results"][0]["n"] == (4 if succeeds else None)
