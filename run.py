import argparse
import os
import signal
import tempfile
from dataclasses import asdict
from pathlib import Path

import yaml

from scripts import experiment_records

ROOT = Path(__file__).resolve().parent
DATASETS = ("mathverse", "mathvista", "seed", "mme", "realworldqa", "capture", "ai2d", "crpe")
MODELS = ("InternVL3-1B", "InternVL3-2B", "Qwen3.5-0.8B", "Qwen3.5-2B", "Ministral3-3B", "Gemma4-E2B")


def run_dataset(args, dataset, settings, config, checkpoint):
    from vider.benchmark import run_benchmark

    task = dataset + "_20"
    run_dir = Path(tempfile.mkdtemp(prefix=f"ViDeR_{args.model}_{dataset}_", dir=args.output))
    log = run_dir / "run.log"
    log.touch()
    minibatch = settings.get("minibatch_prompts", 1)
    frozen = {
        "method": "ViDeR",
        "paths": {"model_name": args.model, "backbone": str(checkpoint), "data_local_dir": str(args.data_root)},
        "datasets": [task],
        "prompt_family": "boxed",
        "training": {**settings, "minibatch_prompts": minibatch},
        "vider": asdict(config),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))
    manifest = experiment_records.start(
        argparse.Namespace(
            root=args.output,
            directory=run_dir,
            log=log,
            config=run_dir / "config.yaml",
            method="ViDeR",
            model=str(checkpoint),
            seed=settings["seed"],
            data_dir=str(args.data_root),
            gpus=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            datasets=[task],
            legacy_scores=None,
        )
    )
    print(f"Run record: {manifest}", flush=True)
    exit_code = 1
    try:
        experiment_records.record_dataset(manifest, task, log, 0, begin=True)
        with log.open("a", buffering=1) as stream:

            def report(message):
                print(message, flush=True)
                print(message, file=stream)

            score, count = run_benchmark(
                checkpoint,
                args.data_root / task,
                dataset,
                args.image_root,
                settings,
                config,
                minibatch,
                report,
            )
            report(
                f"Final validation metrics: {{'val-ttrl/sample_accuracy': {score}, 'val-ttrl/sample_count': {count}}}"
            )
        exit_code = 0
    except KeyboardInterrupt:
        exit_code = 130
        raise
    except SystemExit as error:
        exit_code = error.code if isinstance(error.code, int) else 1
        raise
    except Exception as error:
        with log.open("a") as stream:
            print(f"{type(error).__name__}: {error}", file=stream)
        raise
    finally:
        experiment_records.record_dataset(manifest, task, log, exit_code)
        experiment_records.sync_record(manifest, exit_code)


def main():
    parser = argparse.ArgumentParser(description="Adapt and evaluate ViDeR on a benchmark.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("dataset", nargs="?", choices=DATASETS, help="Run all eight benchmarks when omitted.")
    parser.add_argument("--model-root", type=Path, default=os.environ.get("MODEL_ROOT"))
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"))
    parser.add_argument("--image-root", type=Path, default=os.environ.get("IMAGE_ROOT"))
    parser.add_argument("--output", type=Path, default=os.environ.get("RESULT_ROOT", "result"))
    args = parser.parse_args()
    if args.model_root is None or args.data_root is None:
        parser.error("Set MODEL_ROOT and DATA_ROOT or pass --model-root and --data-root.")
    from vider.config import ViDeRConfig

    checkpoint = (args.model_root / args.model).resolve()
    args.data_root = args.data_root.resolve()
    settings = yaml.safe_load((ROOT / "configs/benchmarks.yaml").read_text())["training"]
    config = ViDeRConfig.from_yaml(ROOT / "configs/ViDeR.yaml")
    for dataset in (args.dataset,) if args.dataset else DATASETS:
        args.output.mkdir(parents=True, exist_ok=True)
        run_dataset(args, dataset, settings, config, checkpoint)


def stop(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()