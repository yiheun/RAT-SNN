"""Validated numeric trial input and atomic, portable experiment output."""
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value):
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonable(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def code_digest():
    paths = [*ROOT.glob("*.py"), *ROOT.joinpath("rat_snn_core").glob("*.py")]
    return hashlib.sha256(json.dumps(
        {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}, sort_keys=True
    ).encode()).hexdigest()


def load_manifest(path, expected_dataset=None):
    from rat_snn_core.data_standardization import DETrial, validate_trials
    from rat_snn_core.electrode_metadata import BAND_NAMES, CHANNEL_NAMES
    from rat_snn_core.evaluation_protocols import personalized_partitions
    from rat_snn_core.settings import DATASETS
    path = Path(path).resolve()
    meta = json.loads(path.read_text(encoding="utf-8"))
    dataset = meta["dataset"]
    if meta.get("schema_version") != 1 or dataset not in DATASETS:
        raise ValueError("Unsupported manifest schema or dataset")
    if expected_dataset is not None and dataset != expected_dataset:
        raise ValueError("Manifest dataset and --dataset disagree")
    if tuple(meta.get("channels", ())) != CHANNEL_NAMES or tuple(meta.get("bands", ())) != BAND_NAMES:
        raise ValueError("Manifest must declare the exact 62-electrode and five-band order")
    if meta.get("feature_kind") not in ("de_movingAve", "DE", "synthetic"):
        raise ValueError("Expected original DE features; do not substitute PSD or LDS silently")
    if meta.get("frame_seconds") != {"SEED": 1, "SEED-IV": 4, "SEED-V": 4}[dataset]:
        raise ValueError("DE observation duration differs from the submitted paper")
    spec, trials = DATASETS[dataset], []
    for row in meta["trials"]:
        for field in ("subject", "session", "trial", "label"):
            if type(row[field]) is not int:
                raise ValueError(f"Integer {field} required")
        if not (1 <= row["subject"] <= spec.subjects and 1 <= row["session"] <= 3
                and 1 <= row["trial"] <= spec.trials_per_session and 0 <= row["label"] < spec.classes):
            raise ValueError(f"Invalid trial identity or label: {row}")
        file = (path.parent / row["file"]).resolve()
        if not file.is_relative_to(path.parent):
            raise ValueError("Manifest trials must be under the dataset root")
        if sha256_file(file) != row["sha256"]:
            raise ValueError(f"Data checksum mismatch: {file}")
        with np.load(file, allow_pickle=False) as item:
            frames = np.asarray(item["frames"], dtype=np.float32)
        if len(frames) != row["n_frames"]:
            raise ValueError(f"Frame count mismatch: {file}")
        trials.append(DETrial(row["subject"], row["session"], row["trial"], row["label"], frames))
    validate_trials(trials)
    units = sorted({(t.subject, t.session) for t in trials})
    for subject, session in units:
        personalized_partitions(dataset, [t for t in trials if (t.subject, t.session) == (subject, session)])
    return meta, sorted(trials, key=lambda t: t.identity), sha256_file(path)


def require_complete_dataset(dataset, trials):
    from rat_snn_core.settings import DATASETS
    spec = DATASETS[dataset]
    if {(t.subject, t.session) for t in trials} != {
        (s, v) for s in range(1, spec.subjects + 1) for v in (1, 2, 3)
    }:
        raise ValueError("Personalized source exclusions require the complete dataset: all subjects x 3 sessions")


def write_manifest(output, dataset, rows, feature_kind, source_info=None):
    from rat_snn_core.electrode_metadata import BAND_NAMES, CHANNEL_NAMES
    meta = {"schema_version": 1, "dataset": dataset, "synthetic": feature_kind == "synthetic",
            "feature_kind": feature_kind, "frame_seconds": {"SEED": 1, "SEED-IV": 4, "SEED-V": 4}[dataset],
            "channels": CHANNEL_NAMES, "bands": BAND_NAMES, "source_info": source_info or {},
            "trials": sorted(rows, key=lambda r: (r["subject"], r["session"], r["trial"]))}
    path = Path(output) / "manifest.json"
    atomic_json(path, meta)
    load_manifest(path, dataset)
    return path


def save_trial(output, subject, session, trial, label, frames):
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[1:] != (62, 5) or len(frames) < 4 or not np.isfinite(frames).all():
        raise ValueError(f"Invalid DE shape/values for {(subject, session, trial)}: {frames.shape}")
    relative = f"trials/s{subject:02d}_v{session}_t{trial:02d}.npz"
    path = Path(output) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing duplicate/overwrite trial: {path}")
    np.savez_compressed(path, frames=frames)
    return {"subject": int(subject), "session": int(session), "trial": int(trial), "label": int(label),
            "file": relative, "n_frames": len(frames), "sha256": sha256_file(path)}
