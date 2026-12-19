#!/usr/bin/env python3
"""Convert original DE frames without fitting statistics or making windows."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from server_io import save_trial, write_manifest

# Preserved loader_seediv.py labels; compare against your dataset's ReadMe.txt.
SEED_IV_LABELS = {
    1: [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3],
    2: [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1],
    3: [1,2,2,1,3,3,3,1,1,2,1,0,2,3,3,0,2,3,0,0,2,0,1,0],
}


def axis_order(array, layout):
    x = np.asarray(array)
    if layout == "L62B":
        return x
    if layout == "62LB":
        return x.transpose(1, 0, 2)
    if layout == "LB62":
        return x.transpose(0, 2, 1)
    raise ValueError(f"Unsupported explicit layout: {layout}")


def convert_native(args):
    root = Path(args.root).resolve()
    if args.format == "seed":
        labels_path = Path(args.labels) if args.labels else root / "label.mat"
        raw = np.asarray(loadmat(labels_path)["label"]).ravel()
        if len(raw) != 15 or set(raw.tolist()) != {-1, 0, 1}:
            raise ValueError("SEED label.mat must contain 15 labels in {-1,0,1}")
        labels = {session: [int(v + 1) for v in raw] for session in (1, 2, 3)}
        by_subject = {}
        for file in root.glob("*.mat"):
            match = re.fullmatch(r"(\d+)_(\d{8})", file.stem)
            if match:
                by_subject.setdefault(int(match[1]), []).append(file)
        entries = []
        for subject, files in sorted(by_subject.items()):
            if len(files) != 3:
                raise ValueError(f"SEED subject {subject} needs exactly 3 dated files")
            entries.extend((subject, session, file) for session, file in enumerate(sorted(files), 1))
        dataset, n_trials = "SEED", 15
    else:
        labels = SEED_IV_LABELS
        if args.labels:
            labels = {int(k): v for k, v in json.loads(Path(args.labels).read_text()).items()}
        if set(labels) != {1, 2, 3} or any(len(v) != 24 or set(v) != set(range(4)) for v in labels.values()):
            raise ValueError("SEED-IV labels JSON must map sessions 1,2,3 to 24 zero-based labels each")
        entries = []
        for session in (1, 2, 3):
            for file in sorted((root / str(session)).glob("*.mat")):
                match = re.fullmatch(r"(\d+)_(\d{8})", file.stem)
                if match:
                    entries.append((int(match[1]), session, file))
        dataset, n_trials = "SEED-IV", 24
    if not entries:
        raise ValueError("No matching feature files found; check the dataset root")
    rows = []
    for subject, session, file in entries:
        mat = loadmat(file)
        for trial in range(1, n_trials + 1):
            key = f"de_movingAve{trial}"
            if key not in mat:
                raise KeyError(f"{file} missing {key}; no automatic LDS/PSD fallback")
            frames = axis_order(mat[key], "62LB")
            rows.append(save_trial(args.out, subject, session, trial, labels[session][trial - 1], frames))
        print(f"Converted subject={subject} session={session}: {file.name}", flush=True)
    return write_manifest(args.out, dataset, rows, "de_movingAve",
                          {"root": str(root), "format": args.format,
                           "labels": labels, "SEED_session_order": "ascending date within subject"})


def convert_index(args):
    index = Path(args.index).resolve()
    rows = []
    with index.open(newline="", encoding="utf-8-sig") as handle:
        source = list(csv.DictReader(handle))
    required = {"subject", "session", "trial", "label", "path", "key", "layout"}
    if not source or not required.issubset(source[0]):
        raise ValueError("Index requires subject,session,trial,label,path,key,layout")
    for row in source:
        file = (index.parent / row["path"]).resolve()
        if file.suffix.lower() == ".mat":
            x = loadmat(file)[row["key"]]
        elif file.suffix.lower() == ".npy":
            x = np.load(file, allow_pickle=False)
        elif file.suffix.lower() == ".npz":
            with np.load(file, allow_pickle=False) as item:
                x = item[row["key"]]
        else:
            raise ValueError(f"Use numeric MAT, NPY or NPZ trial arrays: {file}")
        rows.append(save_trial(args.out, *(int(row[k]) for k in ("subject", "session", "trial", "label")),
                               axis_order(x, row["layout"])))
    feature = "DE" if args.dataset == "SEED-V" else "de_movingAve"
    return write_manifest(args.out, args.dataset, rows, feature, {"index": str(index)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="format", required=True)
    for name in ("seed", "seediv"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True)
        p.add_argument("--labels", help="SEED label.mat; SEED-IV optional labels JSON")
        p.add_argument("--out", required=True)
    p = sub.add_parser("indexed")
    p.add_argument("--dataset", required=True, choices=("SEED", "SEED-IV", "SEED-V"))
    p.add_argument("--index", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("seedv", help="SEED-V native subject_id_123.npz archives")
    p.add_argument("--root", required=True, help="EEG_DE_features directory, or one subject archive for import checking")
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    destination = Path(args.out)
    if destination.exists() and any(destination.iterdir()):
        parser.error("--out must be a new or empty directory; existing data will not be overwritten")
    destination.mkdir(parents=True, exist_ok=True)
    if args.format == "seedv":
        from seedv_native import convert_seedv
        path = convert_seedv(args)
    else:
        path = convert_index(args) if args.format == "indexed" else convert_native(args)
    print(f"Manifest ready: {path}")


if __name__ == "__main__":
    main()
