<div align="center">
  <h1>ViDeR: Same Answer, Different Evidence</h1>
  <h3>Visual Dependence Rewards for Test-Time Reinforcement Learning</h3>
  <p>
    <a href="https://arxiv.org/abs/2611.40308"><img src="https://img.shields.io/badge/arXiv-2611.40308-75649B.svg" alt="arXiv" /></a>
    <a href="https://zhangzhen258.github.io/ViDeR/"><img src="https://img.shields.io/badge/Project%20Page-ViDeR-58487d.svg" alt="Project Page" /></a>
  </p>
  <p>
    <strong>Zhen Zhang</strong><sup>1,*</sup>, <strong>Wenfang Sun</strong><sup>2,*</sup>, <strong>Cheng Li</strong><sup>3</sup>, <strong>Le Wu</strong><sup>1,&dagger;</sup>, <strong>Hefei Xu</strong><sup>1</sup>, <strong>Yingjun Du</strong><sup>2</sup>, <strong>Min Hou</strong><sup>1</sup>, <strong>Cees G. M. Snoek</strong><sup>2</sup>
  </p>
  <p>
    <sup>1</sup>Hefei University of Technology &nbsp;&middot;&nbsp; <sup>2</sup>University of Amsterdam &nbsp;&middot;&nbsp; <sup>3</sup>Jianghuai Advance Technology Center<br />
    <sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author
  </p>
</div>

---

## Overview

Consensus-based test-time reinforcement learning rewards responses solely by final-answer agreement, treating visually grounded reasoning and language-prior shortcuts identically. **ViDeR** augments answer consensus with a response-specific measure of sensitivity to visual evidence: it accumulates each response's reasoning-token attention to locate and black out the top-&rho;% attended image patches while preserving surrounding context, teacher-forces the *same* response under the original and occluded images to measure attention-weighted token likelihood drop, and modulates answer-frequency rewards—requiring **no answer labels, no region annotations, and no extra rollouts**.

## Installation

Run the commands from the repository root on Linux. The benchmark runner uses Python 3.11, Transformers, and a CUDA GPU with `bfloat16` support.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[benchmarks]'
```

## Repository Structure

- `configs/ViDeR.yaml`: ViDeR reward and occlusion hyperparameters.
- `configs/benchmarks.yaml`: Shared training and decoding settings.
- `vider/attention.py`, `vider/regions.py`, `vider/views.py`: Attention probing and attention-guided visual occlusion.
- `vider/scoring.py`, `vider/trainer.py`, `vider/worker.py`: Teacher-forced log-probability scoring, visual-dependence rewards, and GRPO update preparation.
- `vider/benchmark.py`, `run.py`: End-to-end test-time adaptation and evaluation runner.

## Benchmark Data and Checkpoints

Set `MODEL_ROOT` to the directory containing the model folders and `DATA_ROOT` to the directory containing the benchmark folders.

```bash
export MODEL_ROOT=/path/to/checkpoints
export DATA_ROOT=/path/to/benchmarks
```

For an `InternVL3-1B` run on `mathverse`, the checkpoint goes in `$MODEL_ROOT/InternVL3-1B/`. The two data files go in `$DATA_ROOT/mathverse_20/` as `train.parquet` and `test.parquet`.

Each training split contains 20 unlabeled image-question pairs. Store chat messages in `prompt`, the image in `images`, the task in `data_source` (`GPQA-TTT` for choices, `Capture-TTT` for counts), and options in `extra_info`. Test rows use `reward_model.ground_truth`. Image paths may be relative to the split directory or to `IMAGE_ROOT`. For MathVerse, keep the first row for each distinct combination of prompt, full image path, and answer in the boxed test split. This gives 1,427 examples.

## Run ViDeR

Choose one model. Each command adapts a fresh copy of the checkpoint on each of the eight benchmarks for two epochs, then evaluates on its full test split.

```bash
python run.py InternVL3-1B
python run.py InternVL3-2B
python run.py Qwen3.5-0.8B
python run.py Qwen3.5-2B
python run.py Ministral3-3B
python run.py Gemma4-E2B
```

To run one benchmark, append its name:

```bash
python run.py InternVL3-1B mathverse
```

Available datasets are `mathverse`, `mathvista`, `seed`, `mme`, `realworldqa`, `capture`, `ai2d`, and `crpe`. Results are saved in `result/<run>/result.json`. CAPTURe reports `1 - SMAPE` and the other seven benchmarks report accuracy. Default hyperparameters are defined in `configs/ViDeR.yaml` and `configs/benchmarks.yaml`.

## Citation

If you find ViDeR useful for your research, please consider citing:

```bibtex
@article{zhang2026vider,
  title   = {Same Answer, Different Evidence: Visual Dependence Rewards for Test-Time Reinforcement Learning},
  author  = {Zhang, Zhen and Sun, Wenfang and Li, Cheng and Wu, Le and Xu, Hefei and Du, Yingjun and Hou, Min and Snoek, Cees G. M.},
  journal = {arXiv preprint arXiv:2611.40308},
  year    = {2026}
}
```
