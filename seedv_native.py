"""Reader for the supplied SEED-V data/label serialized NumPy dictionaries.

Flattening follows TorchEEG's SEEDVFeatureDataset: row.reshape(62, 5).
Only the NumPy constructors present in the supplied archive are allowed.
Use dataset archives from a trusted source; this is not a general pickle loader.
"""
import io
import json
import pickle
import re
from pathlib import Path

import numpy as np

from rat_snn_core.electrode_metadata import CHANNEL_NAMES
from server_io import ROOT, save_trial, sha256_file, write_manifest

METADATA = json.loads((ROOT / "reference/seedv_metadata/metadata.json").read_text())


class NumpyDictionaryReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"),
                              ("numpy._core.multiarray", "_reconstruct"),
                              ("numpy", "ndarray"), ("numpy", "dtype")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unsupported serialized constructor: {module}.{name}")


def read_subject(file):
    file = Path(file)
    match = re.fullmatch(r"(\d+)_123(?:\(\d+\))?\.npz", file.name)
    if not match or not 1 <= int(match[1]) <= 16:
        raise ValueError("Expected subject_id_123.npz, subject IDs 1..16")
    if tuple(METADATA["channels"]) != CHANNEL_NAMES:
        raise ValueError("Supplied SEED-V channel metadata differs from the model")
    dictionaries = {}
    with np.load(file, allow_pickle=False) as archive:
        for key in ("data", "label"):
            value = archive[key]
            if value.shape != () or value.dtype.kind != "S":
                raise ValueError(f"{key}: expected a scalar serialized byte string as in the supplied sample")
            dictionaries[key] = NumpyDictionaryReader(io.BytesIO(value.tobytes())).load()
    data, labels = dictionaries["data"], dictionaries["label"]
    for item in (data, labels):
        if (type(item) is not dict or any(type(k) is not int for k in item)
                or set(item) != set(range(45))):
            raise ValueError("Expected exactly 45 trial keys 0..44 in both data and label")
    result = []
    for key in range(45):
        x, y = np.asarray(data[key]), np.asarray(labels[key])
        session, trial = key // 15 + 1, key % 15 + 1
        expected_label = METADATA["labels"][str(session)][trial - 1]
        if (x.ndim != 2 or x.shape[1] != 310 or len(x) < 4 or x.dtype.kind not in "fi"
                or not np.isfinite(x).all()):
            raise ValueError(f"Trial {key}: expected finite numeric [L>=4,310] DE frames")
        if (y.shape != (len(x),) or y.dtype.kind not in "fi" or not np.isfinite(y).all()
                or not np.all(y == expected_label)):
            raise ValueError(f"Trial {key}: labels/count disagree with session {session} trial {trial} official table")
        frames = x.reshape(len(x), 62, 5).astype(np.float32)
        if not np.isfinite(frames).all():
            raise ValueError("Features overflow float32")
        result.append((int(match[1]), session, trial, int(expected_label), frames))
    return result


def convert_seedv(args):
    root = Path(args.root).resolve()
    candidates = [root] if root.is_file() else sorted(root.glob("*.npz"))
    files = [f for f in candidates if re.fullmatch(r"\d+_123(?:\(\d+\))?\.npz", f.name)]
    subjects = [int(f.name.split("_")[0]) for f in files]
    if not files or len(subjects) != len(set(subjects)):
        raise ValueError("Need one unique subject_id_123.npz per subject; remove duplicate copies from input folder")
    rows, sources = [], []
    for file in files:
        subject_trials = read_subject(file)
        rows.extend(save_trial(args.out, *trial) for trial in subject_trials)
        sources.append({"name": file.name, "sha256": sha256_file(file)})
        print(f"Converted {file.name}: 3 sessions, 45 trials", flush=True)
    return write_manifest(args.out, "SEED-V", rows, "DE", {
        "format": "SEED-V native data/label bytes, 45 trial keys 0..44",
        "flat_order": "channel_major_62x5", "sources": sources,
        "metadata_sha256": sha256_file(ROOT / "reference/seedv_metadata/metadata.json"),
        "subjects_present": sorted(subjects), "complete_16_subjects": set(subjects) == set(range(1,17))})
