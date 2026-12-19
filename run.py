"""Reproducible paper experiment runner. See README.md for scope and outputs."""

import argparse
import json
import os
import platform
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from rat_snn_core.efficiency import profile
from rat_snn_core.report import summarize, validate_record
from rat_snn_core.settings import DATASETS
from rat_snn_core.studies import PLAN, compute, digest, key, units
from server_io import (
    atomic_json,
    code_digest,
    jsonable,
    load_manifest,
    require_complete_dataset,
)


@contextmanager
def writer_lock(root):
    """The OS releases the advisory lock even after unexpected termination."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SystemExit(f"Cannot lock {root}. Check for another writer.") from error
        yield


def run_dataset(a, dataset, studies):
    dest = a.out / dataset
    with writer_lock(dest):
        if a.summary:
            cfg = json.loads((dest / "config.json").read_text())
            if cfg["dataset"] != dataset or cfg["signature"] != digest(cfg["configuration"]):
                raise ValueError("Invalid results configuration")
            for study in studies:
                summarize(dest / study, study, dataset, cfg["signature"])
            return
        meta, trials, sha = load_manifest(a.data / dataset / "manifest.json", dataset)
        require_complete_dataset(dataset, trials)
        if meta["feature_kind"] == "synthetic" or meta.get("synthetic"):
            raise ValueError("Use the separate synthetic test suite for smoke tests")
        if "sensitivity" in studies and min(len(t.frames) for t in trials) < 8:
            raise ValueError("T=8 requires at least eight frames in every trial")
        cfg = dict(
            dataset=dataset,
            manifest_sha256=sha,
            source_sha256=code_digest(),
            device=a.device,
            torch=str(torch.__version__),
            numpy=np.__version__,
            threads=a.threads,
            python=platform.python_version(),
            cuda=torch.version.cuda,
        )
        sig = digest(cfg)
        config_path = dest / "config.json"
        if config_path.exists() and json.loads(config_path.read_text())["configuration"] != cfg:
            raise ValueError("Data, source or environment changed. Use a separate --out directory.")
        if not a.check:
            atomic_json(config_path, dict(dataset=dataset, configuration=cfg, signature=sig))
        for study in studies:
            folder = dest / study
            jobs = units(study, dataset)
            print(f"{dataset} {study}: {len(jobs)} scheduled", flush=True)
            if a.check:
                continue
            for i, u in enumerate(jobs, 1):
                path = folder / "records" / (key(u) + ".json")
                if path.exists():
                    validate_record(json.loads(path.read_text()), study, dataset, u, sig)
                    continue
                print(f"[{i}/{len(jobs)}] START {study} {key(u)}", flush=True)
                result = compute(study, dataset, trials, u, a.device, dest / "cache", sig)
                record = jsonable(dict(result, unit=u, study=study, dataset=dataset, signature=sig))
                validate_record(record, study, dataset, u, sig)
                atomic_json(path, record)
                print(f"[{i}/{len(jobs)}] DONE {study} {key(u)}", flush=True)
                if a.limit:
                    a.limit -= 1
                    if not a.limit:
                        summarize(folder, study, dataset, sig)
                        return True
            summarize(folder, study, dataset, sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", "profile", *PLAN])
    parser.add_argument("--dataset", choices=list(DATASETS), help="default: every applicable dataset")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--limit", type=int, help="stop after N new units, without changing their training budgets"
    )
    parser.add_argument(
        "--timing", action="store_true", help="profile only: also time 50 warm-ups + 300 passes"
    )
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--summary", action="store_true", help="rebuild tables from unit records")
    g.add_argument("--check", action="store_true", help="validate manifests without training")
    a = parser.parse_args()
    if a.threads < 1 or (a.limit is not None and a.limit < 1):
        parser.error("Use positive limits and thread counts")
    if a.timing and a.study != "profile":
        parser.error("Use profile --timing separately on an idle device")
    if a.device == "cuda" and not torch.cuda.is_available() and not a.summary:
        parser.error("CUDA unavailable")
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.study == "profile":
        if a.summary or a.check or a.limit or a.dataset:
            parser.error("Profile uses the SEED-V architecture only")
        result = profile(a.device, a.timing)
        hardware = torch.cuda.get_device_name(0) if a.device == "cuda" else platform.processor()
        atomic_json(
            a.out / ("timing_" + a.device + ".json" if a.timing else "profile.json"),
            dict(
                device=a.device,
                hardware=hardware,
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                threads=a.threads,
                models=result,
            ),
        )
        for name, values in result.items():
            print(name, {k: v for k, v in values.items() if k != "passes_ms"})
        return
    for dataset in [a.dataset] if a.dataset else DATASETS:
        studies = [s for s, (ds, _, _) in PLAN.items() if dataset in ds and a.study in (s, "all")]
        if not studies:
            if a.dataset:
                parser.error("Dataset is outside this study")
            continue
        if run_dataset(a, dataset, studies):
            break


if __name__ == "__main__":
    main()
