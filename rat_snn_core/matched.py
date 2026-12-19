#!/usr/bin/env python3
"""Matched PLIF / GRU controls; trial-disjoint personalized protocol; ten seeds."""

import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from rat_snn_core.data_standardization import (
    prepare_source_units,
    prepare_training_and_evaluation,
)
from rat_snn_core.evaluation_metrics import trial_metrics
from rat_snn_core.evaluation_protocols import (
    personalized_partitions,
    personalized_source_pool,
)
from rat_snn_core.pathway_objectives import (
    classification_objective,
    rehearsal_objective,
)
from rat_snn_core.settings import DATASETS
from rat_snn_core.training_personalization import (
    copy_pretrained_state,
    seed_random_generators,
)
from rat_snn_core.trial_batch_sampling import SourceTrialSampler, TargetTrialSampler
from rat_snn_core.trial_logit_fusion import (
    fuse_trial_logits,
    predict_trial_logits,
    select_fusion,
)
from server_io import atomic_json, jsonable

from .matched_models import CONDITIONS, ENCODERS, build

# Same budget, sampler, optimizer and objective for all SIX controlled models.
BUDGET = {
    "pretrain_epochs": 8,
    "adapt_epochs": 12,
    "source_trials_per_class": 4,
    "windows_per_trial": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-3,
    "label_smoothing": 0.05,
    "trial_loss_weight": 0.5,
    "replay_weight": 0.5,
    "gradient_clip": 5.0,
    "checkpoint": "fixed final epoch",
}


def derived_seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little")


def save_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_torch(path, config_id):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["config_id"] != config_id:
        raise ValueError(f"Foreign checkpoint: {path}")
    return payload


def update(model, optimizer, batch, replay=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = classification_objective(model(batch.windows), batch.labels, batch.parent_trial_ids)
    if replay is not None:
        source_loss = classification_objective(
            model(replay.windows), replay.labels, replay.parent_trial_ids
        )
        loss = rehearsal_objective(loss, source_loss, weight=BUDGET["replay_weight"])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), BUDGET["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def train(model, training, source, classes, seed, device, stage, budget, steps=None):
    seed_random_generators(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=budget["learning_rate"], weight_decay=budget["weight_decay"]
    )
    sampler = SourceTrialSampler(
        training if stage == "pretrain" else source,
        classes,
        np.random.default_rng(derived_seed(seed, "source")),
    )
    if stage == "adapt":
        target = TargetTrialSampler(
            training, classes, np.random.default_rng(derived_seed(seed, "target"))
        )
    history = []
    epochs = budget["pretrain_epochs" if stage == "pretrain" else "adapt_epochs"]
    for epoch in range(1, epochs + 1):
        losses = []
        if stage == "pretrain":
            count = steps or max(
                math.ceil(len(pool) / budget["source_trials_per_class"])
                for pool in sampler.pools.values()
            )
            for _ in range(count):
                batch = sampler.select([budget["source_trials_per_class"]] * classes).to(device)
                losses.append(update(model, optimizer, batch))
        else:
            for batch, replay in target.adaptation_epoch(sampler, steps=steps):
                losses.append(update(model, optimizer, batch.to(device), replay.to(device)))
        history.append({"epoch": epoch, "training_loss": float(np.mean(losses))})
    print(f"    {stage} epochs={epochs} final_loss={history[-1]['training_loss']:.5f}", flush=True)
    return history


def checkpoint(path, model, config_id, condition, seed, standardizer=None, metadata=None):
    payload = {
        "format": "rat_matched_v1",
        "config_id": config_id,
        "condition": condition,
        "seed": int(seed),
        "architecture": model.specification(),
        "model_state": copy_pretrained_state(model),
        "metadata_json": json.dumps(jsonable(metadata or {}), sort_keys=True),
    }
    if standardizer is not None:
        payload["standardizer"] = {
            "mean": torch.tensor(standardizer.mean),
            "std": torch.tensor(standardizer.std),
            "epsilon": standardizer.epsilon,
            "clip": standardizer.clip,
        }
    save_torch(path, payload)


def load_done(path, config_id):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record["config_id"] != config_id:
        raise ValueError(f"Foreign component record: {path}")
    return record


def evaluate_unit(
    dataset, trials, subject, session, seed, device, unit_dir, config_id, budget=None, steps=None
):
    budget = budget or BUDGET
    started = time.monotonic()
    classes = DATASETS[dataset].classes
    target = [t for t in trials if (t.subject, t.session) == (subject, session)]
    source = personalized_source_pool(trials, subject, session)
    source_windows, _ = prepare_source_units(source)
    partitions = personalized_partitions(dataset, target)
    component = {}
    # Each condition has its own durable result; interruption loses at most unfinished stage.
    for condition in CONDITIONS:
        component_file = unit_dir / condition / "result.json"
        done = load_done(component_file, config_id)
        if done is not None:
            for b in done["blocks"]:
                name = f"block{b['test_block']}" if b["test_block"] is not None else "block0"
                if not (unit_dir / condition / (name + ".pt")).is_file():
                    raise ValueError(f"Missing final checkpoint: {unit_dir / condition / name}")
            component[condition] = done
            print(f"  SKIP completed {condition}", flush=True)
            continue
        print(f"  CONDITION {condition}", flush=True)
        initialization_seed = derived_seed(seed, subject, session, "initialization")
        model = build(condition, classes, initialization_seed).to(device)
        source_path = unit_dir / condition / "source.pt"
        if source_path.exists():
            payload = load_torch(source_path, config_id)
            model.load_state_dict(payload["model_state"])
            pretraining = json.loads(payload["metadata_json"])["history"]
        else:
            pretraining = train(
                model,
                source_windows,
                None,
                classes,
                derived_seed(seed, subject, session, "pretrain"),
                device,
                "pretrain",
                budget,
                steps,
            )
            checkpoint(source_path, model, config_id, condition, seed, metadata={"history": pretraining})
        source_state = copy_pretrained_state(model)
        blocks = []
        for partition in partitions:
            block = partition.test_block
            block_name = f"block{block}" if block is not None else "block0"
            block_file = unit_dir / condition / (block_name + ".json")
            done = load_done(block_file, config_id)
            if done is not None:
                if not (unit_dir / condition / (block_name + ".pt")).is_file():
                    raise ValueError("Completed block has no checkpoint")
                blocks.append(done)
                continue
            oof_ids, oof_labels, oof_logits, fold_reports = [], [], [], []
            for fold_index, (adaptation, validation) in enumerate(partition.validation_folds, 1):
                fold_path = unit_dir / condition / f"{block_name}_fold{fold_index}.json"
                report = load_done(fold_path, config_id)
                if report is None:
                    train_windows, validation_windows, _ = prepare_training_and_evaluation(
                        adaptation, validation
                    )
                    model.load_state_dict(source_state, strict=True)
                    print(f"    block={block} fold={fold_index}", flush=True)
                    history = train(
                        model,
                        train_windows,
                        source_windows,
                        classes,
                        derived_seed(seed, subject, session, block, fold_index, "adapt"),
                        device,
                        "adapt",
                        budget,
                        steps,
                    )
                    report = {
                        "config_id": config_id,
                        "fold": fold_index,
                        "training_ids": [t.identity for t in adaptation],
                        "validation_ids": [t.identity for t in validation],
                        "labels": [t.label for t in validation],
                        "logits": predict_trial_logits(model, validation_windows, device),
                        "history": history,
                    }
                    atomic_json(fold_path, report)
                fold_reports.append(report)
                oof_ids.extend(tuple(x) for x in report["validation_ids"])
                oof_labels.extend(report["labels"])
                oof_logits.extend(report["logits"])
            expected = {t.identity for t in partition.training}
            if len(oof_ids) != len(set(oof_ids)) or set(oof_ids) != expected:
                raise ValueError("Validation must cover every training trial exactly once")
            training_windows, testing_windows, stats = prepare_training_and_evaluation(
                partition.training, partition.testing
            )
            model.load_state_dict(source_state, strict=True)
            history = train(
                model,
                training_windows,
                source_windows,
                classes,
                derived_seed(seed, subject, session, block, "final"),
                device,
                "adapt",
                budget,
                steps,
            )
            z = predict_trial_logits(model, testing_windows, device)
            labels = [t.label for t in partition.testing]
            save_path = unit_dir / condition / (block_name + ".pt")
            checkpoint(
                save_path,
                model,
                config_id,
                condition,
                seed,
                stats,
                {
                    "dataset": dataset,
                    "subject": subject,
                    "session": session,
                    "test_block": block,
                    "train_ids": [t.identity for t in partition.training],
                    "history": history,
                },
            )
            result = {
                "config_id": config_id,
                "test_block": block,
                "training_ids": [t.identity for t in partition.training],
                "validation_ids": oof_ids,
                "validation_labels": oof_labels,
                "validation_logits": oof_logits,
                "test_ids": [t.identity for t in partition.testing],
                "test_labels": labels,
                "test_logits": z,
                "folds": fold_reports,
                "final_history": history,
                "test_metrics": trial_metrics(labels, z.argmax(1), classes),
            }
            atomic_json(block_file, result)
            blocks.append(jsonable(result))
        all_ids = [tuple(x) for b in blocks for x in b["test_ids"]]
        if len(all_ids) != len(set(all_ids)):
            raise AssertionError("Repeated target test trials")
        y = [v for b in blocks for v in b["test_labels"]]
        z = np.concatenate([b["test_logits"] for b in blocks])
        component[condition] = {
            "config_id": config_id,
            "condition": condition,
            "architecture": model.specification(),
            "pretraining": pretraining,
            "blocks": blocks,
            "score": trial_metrics(y, z.argmax(1), classes),
        }
        atomic_json(component_file, component[condition])
    scores = {c: component[c]["score"] for c in CONDITIONS}
    fusions = {}
    for temporal in ENCODERS:
        g, r = component[f"{temporal}_de"], component[f"{temporal}_centered_dasm"]
        blocks, all_y, all_z = [], [], []
        for gb, rb in zip(g["blocks"], r["blocks"]):
            for field in (
                "validation_ids",
                "validation_labels",
                "test_ids",
                "test_labels",
                "training_ids",
            ):
                if gb[field] != rb[field]:
                    raise ValueError(f"Misaligned fusion trials: {field}")
            parameters, val_score = select_fusion(
                np.asarray(gb["validation_logits"]),
                np.asarray(rb["validation_logits"]),
                gb["validation_labels"],
                [tuple(x) for x in gb["validation_ids"]],
                [tuple(x) for x in gb["training_ids"]],
                "temperature_scaled",
            )
            z = fuse_trial_logits(
                np.asarray(gb["test_logits"]), np.asarray(rb["test_logits"]), parameters
            )
            all_y.extend(gb["test_labels"])
            all_z.extend(z)
            blocks.append(
                {
                    "test_block": gb["test_block"],
                    "parameters": parameters,
                    "validation_metrics": val_score,
                    "test_logits": z,
                    "test_labels": gb["test_labels"],
                    "test_ids": gb["test_ids"],
                    "test_metrics": trial_metrics(gb["test_labels"], z.argmax(1), classes),
                }
            )
        name = f"{temporal}_fused"
        scores[name] = trial_metrics(all_y, np.asarray(all_z).argmax(1), classes)
        fusions[name] = blocks
    return {
        "config_id": config_id,
        "subject": subject,
        "session": session,
        "run": seed,
        "source_ids": [t.identity for t in source],
        "scores": scores,
        "fusions": fusions,
        "architectures": {c: component[c]["architecture"] for c in CONDITIONS},
        "elapsed_seconds_this_invocation": time.monotonic() - started,
    }
