"""Reconstruct publication tables from test-only unit records without rounding."""

import csv
import json
import os
from collections import defaultdict

import numpy as np

from server_io import atomic_json

from .evaluation_metrics import trial_metrics
from .settings import DATASETS
from .studies import key, units


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def validate_record(record, study, dataset, unit, signature):
    if (
        record["signature"] != signature
        or tuple(record["unit"]) != unit
        or record["study"] != study
        or record["dataset"] != dataset
    ):
        raise ValueError(f"Foreign record for {key(unit)}")
    if study == "firing":
        if set(record["rates"]["rates"]) != {"G1", "G2", "G3", "G4", "G5", "R1"}:
            raise ValueError("Missing spike counts")
        return
    required = {
        "transfer": {"S0", "S0_fixed", "S1", "S2"},
        "matched": {"plif_fused", "gru_fused"},
        "retention": {"full_fusion", "S1"},
        "sensitivity": set(("base", "T1", "T8", "tri0", "tri1", "rate0", "rate01", "reh0", "reh1")),
        "ablation": {
            "full_fusion",
            "without_band_recalibration",
            "without_centering",
            "without_dasm",
            "fixed_lif_fusion",
            "equal_logits",
            "weighted_without_temperature",
        },
        "loso-ablation": {
            "full_fusion",
            "fixed_lif_fusion",
            "equal_logits",
            "weighted_without_temperature",
        },
    }.get(study, {"full_fusion"})
    if not required.issubset(record["fusions"]) or not required.issubset(record["scores"]):
        raise ValueError("Missing a required comparison")
    if study == "retention":
        audit = record["audit"]
        if len(audit["scores"]) != 6 or set(map(tuple, audit["ids"])) & set(
            map(tuple, audit["fit_ids"])
        ):
            raise ValueError("Invalid held-out audit")
    expected = (
        DATASETS[dataset].trials_per_session
        if study.startswith("loso")
        else {"SEED": 6, "SEED-IV": 8, "SEED-V": 15}[dataset]
    )
    for name, metrics in record["scores"].items():
        cm = np.asarray(metrics["confusion_matrix"])
        if (
            cm.shape != (DATASETS[dataset].classes,) * 2
            or cm.sum() != expected
            or not np.isclose(metrics["accuracy"], cm.trace() / expected)
        ):
            raise ValueError(f"{name}: inconsistent trial counts in {unit}")
    for name, blocks in record["fusions"].items():
        ids = [tuple(x) for b in blocks for x in b["test_ids"]]
        if len(ids) != expected or len(set(ids)) != expected or any(x[:2] != unit[:2] for x in ids):
            raise ValueError("Invalid or duplicated test trials")
        labels = [v for b in blocks for v in b["test_labels"]]
        predictions = np.concatenate(
            [
                b["predictions"] if "predictions" in b else np.argmax(b["test_logits"], axis=1)
                for b in blocks
            ]
        )
        observed = trial_metrics(labels, predictions, DATASETS[dataset].classes)
        for metric, v in observed.items():
            if not np.array_equal(record["scores"][name][metric], v):
                raise ValueError(f"{name}: prediction/score discrepancy in {unit}")


def summarize(folder, study, dataset, signature):
    expected = units(study, dataset)
    finished = []
    grouped = defaultdict(list)
    matrices = {}
    trials = []
    for unit in expected:
        path = folder / "records" / (key(unit) + ".json")
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        validate_record(r, study, dataset, unit, signature)
        if study in ("ablation", "transfer", "sensitivity"):
            main = folder.parent / "personalized" / "records" / path.name
            if main.exists():
                ref = json.loads(main.read_text())
                reference = {"sensitivity": "base", "transfer": "S2"}.get(study, "full_fusion")
                if (
                    ref["signature"] != signature
                    or r["fusions"][reference] != ref["fusions"]["full_fusion"]
                ):
                    raise ValueError(
                        "Full-model trials, validation or predictions disagree with the main run"
                    )
        finished.append(unit)
        s, v, seed = unit
        for condition, metrics in r.get("scores", {}).items():
            for metric in ["accuracy", "macro_f1"]:
                grouped[condition, metric, s].append(metrics[metric] * 100)
            matrices[condition] = matrices.get(condition, 0) + np.asarray(metrics["confusion_matrix"])
        for condition, metrics in r.get("audit", {}).get("scores", {}).items():
            for metric, value in metrics.items():
                grouped[condition, "source_" + metric, s].append(100 * value)
        for layer, metrics in r.get("rates", {}).get("rates", {}).items():
            for metric, value in metrics.items():
                grouped[layer, metric, s].append(100 * value)
        if study == "personalized":
            for b in r["fusions"]["full_fusion"]:
                for ident, y, pred in zip(
                    b["test_ids"], b["test_labels"], b["predictions"], strict=True
                ):
                    trials.append(
                        dict(subject=s, session=v, seed=seed, trial=ident[2], label=y, prediction=pred)
                    )
    complete = len(finished) == len(expected)
    status = dict(
        study=study,
        dataset=dataset,
        complete=complete,
        completed=len(finished),
        expected=len(expected),
        missing=[key(x) for x in expected if x not in finished],
    )
    print(f"{dataset} {study}: {len(finished)}/{len(expected)}")
    if not complete:
        for filename in ("predictions.csv", "subjects.csv", "summary.csv", "confusion.json"):
            (folder / filename).unlink(missing_ok=True)
        atomic_json(folder / "status.json", status)
        print("Partial coverage. No final statistics.")
        return status
    n = DATASETS[dataset].subjects
    subjects = []
    summary = []
    vectors = {}

    def describe(condition, metric, values):
        summary.append(
            dict(
                condition=condition,
                metric=metric,
                subjects=n,
                mean=np.mean(values),
                sd=np.std(values, ddof=1),
                variance=np.var(values, ddof=1),
            )
        )

    for condition, metric in sorted(set((a, b) for a, b, _ in grouped)):
        means = []
        for s in range(1, n + 1):
            values = grouped[condition, metric, s]
            if len(values) != len(expected) // n:
                raise ValueError("Condition grid incomplete")
            means.append(np.mean(values))
            subjects.append(dict(subject=s, condition=condition, metric=metric, mean=means[-1]))
        vectors[condition, metric] = np.asarray(means)
        describe(condition, metric, means)
    pairs = []
    if study == "transfer":
        pairs = [("S1", "S0"), ("S1", "S0_fixed"), ("S2", "S1"), ("S2", "S0")]
    elif study == "retention":
        pairs = [("S2_" + p, "S1_" + p) for p in ("global", "regional", "fused")]
        pairs.extend([("full_fusion", "S1"), ("g_full", "g_noreh"), ("r_full", "r_noreh")])
    elif study == "matched":
        pairs = [("plif_" + p, "gru_" + p) for p in ("de", "centered", "centered_dasm", "fused")]
    elif study in ("ablation", "loso-ablation", "sensitivity"):
        ref = "base" if study == "sensitivity" else "full_fusion"
        pairs = [(ref, x) for x in sorted(matrices) if x != ref]
    for a, b in pairs:
        for metric in [m for name, m in vectors if name == a]:
            describe(f"{a} - {b}", metric, vectors[a, metric] - vectors[b, metric])
    if trials:
        counts = matrices["full_fusion"]
        if not np.all(counts.sum(axis=1) == {"SEED": 900, "SEED-IV": 900, "SEED-V": 1440}[dataset]):
            raise ValueError("Unexpected class support across ten runs")
        if not np.isclose(
            np.trace(counts) * 100 / counts.sum(), vectors["full_fusion", "accuracy"].mean()
        ):
            raise ValueError("Confusion matrix / mean ACC mismatch")
        atomic_json(
            folder / "confusion.json",
            dict(counts=counts, percent=100 * counts / counts.sum(1, keepdims=True)),
        )
        write_csv(folder / "predictions.csv", trials)
    write_csv(folder / "subjects.csv", subjects)
    write_csv(folder / "summary.csv", summary)
    for row in summary:
        print("{condition:<38} {metric:<16} {mean:.2f} ± {sd:.2f}".format(**row))
    atomic_json(folder / "status.json", status)
    return status
