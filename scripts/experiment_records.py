import argparse
import csv
import io
import json
import math
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from filelock import FileLock

SCHEMA = "ttrv.experiment.v1"
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NUMBER = r"[-+]?(?:\d*\.?\d+)(?:[eE][-+]?\d+)?"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def atomic_write(path, text):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def persist(path, record):
    record["updated_at"] = now()
    atomic_write(path, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    table = io.StringIO()
    writer = csv.writer(table, delimiter="\t", lineterminator="\n")
    writer.writerow(["dataset", "result"])
    for row in record["results"]:
        score = row.get("score")
        writer.writerow([row["dataset"], format(score, ".12g") if score is not None else row["status"].upper()])
    atomic_write(Path(path).with_name("scores.txt"), table.getvalue())


@contextmanager
def locked(path):
    path = Path(path)
    with FileLock(path.with_name(".result.lock")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported experiment record: {path}")
        yield record
        persist(path, record)


def model_size(value):
    match = re.search(r"(?:^|[-_/])(E?\d+(?:\.\d+)?B)(?:$|[-_/])", str(value), re.I)
    return match[1].upper() if match else "unknown"


def start(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.directory:
        directory = args.directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
    else:
        prefix = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"{args.method}_{model_size(args.model)}_")
        directory = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    path = directory / "result.json"
    if path.exists():
        raise FileExistsError(f"Run already exists: {path}")
    log = args.log.resolve()
    link = directory / "run.log"
    if log != link and not link.exists() and not link.is_symlink():
        link.symlink_to(log)
    config_path = None
    if args.config:
        source = args.config.resolve()
        target = directory / "config.yaml"
        if source != target:
            shutil.copyfile(source, target)
        config_path = str(target)
    import yaml

    config = yaml.safe_load(Path(config_path).read_text()) if config_path else {}
    declared_model_name = (config.get("paths") or {}).get("model_name", args.model)
    resolved_model_size = model_size(declared_model_name)
    record = {
        "schema": SCHEMA,
        "id": directory.name,
        "method": args.method,
        "model": resolved_model_size,
        "checkpoint": args.model,
        "seed": args.seed,
        "gpus": args.gpus,
        "data_dir": args.data_dir,
        "prompt_family": config.get("prompt_family", "unknown"),
        "eval_mcq_parser": os.environ.get("EVAL_MCQ_PARSER", "legacy"),
        "mcq_extract_mode": os.environ.get("MCQ_EXTRACT_MODE", "gpqa"),
        "started_at": now(),
        "status": "running",
        "exit_code": None,
        "log": str(log),
        "config": config_path,
        "legacy_scores": str(args.legacy_scores.resolve()) if args.legacy_scores else None,
        "results": [
            {
                "dataset": ds,
                "metric": "1 - SMAPE" if ds.startswith("capture") else "Accuracy",
                "status": "pending",
                "score": None,
                "n": None,
            }
            for ds in dict.fromkeys(args.datasets)
        ],
    }
    if declared_model_name:
        record["model_name"] = declared_model_name
        record["model_path"] = args.model
    persist(path, record)
    return path


def final_score(text, val_only=False):
    prefix = "Initial validation metrics:" if val_only else "Final validation metrics:"
    lines = [line for line in ANSI.sub("", text).splitlines() if prefix in line]
    if not lines:
        return None
    line = lines[-1]
    for key in [r"val-ttrl/sample_accuracy", r"val-core/[^'\"]+/acc/mean@1"]:
        match = re.search(r"['\"]" + key + r"['\"]:\s*(?:np\.float64\()?(" + NUMBER + ")", line)
        if match:
            score = float(match[1])
            if not math.isfinite(score):
                return None
            count = re.search(r"""['"]val-ttrl/sample_count['"]:\s*(""" + NUMBER + ")", line)
            return {"score": score, "n": int(float(count[1])) if count else None}
    return None


def get_row(record, dataset):
    return next(row for row in record["results"] if row["dataset"] == dataset)


def record_dataset(path, dataset, log, exit_code, val_only=False, begin=False):
    with locked(path) as record:
        row = get_row(record, dataset)
        row["log"] = str(Path(log).resolve())
        if begin:
            row["status"] = "running"
            return
        log_text = read(log)
        result = final_score(log_text, val_only=val_only)
        if result:
            row.update(result)
        row["exit_code"] = exit_code
        row["status"] = "failed" if exit_code else "complete" if result else "missing_result"


def sync_record(path, exit_code=None):
    with locked(path) as record:
        if exit_code is not None:
            record["exit_code"] = exit_code
            record["finished_at"] = now()
            for row in record["results"]:
                if row["status"] in ("running", "pending"):
                    row["status"] = "interrupted" if exit_code else "missing_result"
            record["status"] = (
                "failed"
                if exit_code or any(r["status"] == "failed" for r in record["results"])
                else "complete"
                if all(r["status"] == "complete" for r in record["results"])
                else "missing_result"
            )


def main():
    parser = argparse.ArgumentParser(description="ViDeR experiment records")
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("start")
    init.add_argument("--root", type=Path, required=True)
    init.add_argument("--directory", type=Path)
    init.add_argument("--log", type=Path, required=True)
    init.add_argument("--config", type=Path)
    init.add_argument("--legacy-scores", type=Path)
    init.add_argument("--method", required=True)
    init.add_argument("--model", default="")
    init.add_argument("--seed", default="")
    init.add_argument("--gpus", default="")
    init.add_argument("--data-dir", default="")
    init.add_argument("--datasets", nargs="+", required=True)
    update = commands.add_parser("record")
    update.add_argument("--manifest", type=Path, required=True)
    update.add_argument("--dataset", required=True)
    update.add_argument("--log", type=Path, required=True)
    update.add_argument("--exit-code", type=int, default=0)
    update.add_argument("--val-only", action="store_true")
    update.add_argument("--begin", action="store_true")
    sync = commands.add_parser("sync")
    sync.add_argument("--manifest", type=Path, required=True)
    sync.add_argument("--exit-code", type=int)
    args = parser.parse_args()
    if args.action == "start":
        print(start(args))
    elif args.action == "record":
        record_dataset(args.manifest, args.dataset, args.log, args.exit_code, args.val_only, args.begin)
    else:
        sync_record(args.manifest, args.exit_code)


if __name__ == "__main__":
    main()
