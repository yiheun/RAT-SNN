"""Shared component training, resumable folds and nested LOSO ablation."""

import hashlib
import json
import math
import os
from dataclasses import asdict

import numpy as np
import torch

from rat_snn_core.component_ablations import build_pathways, parameter_counts
from rat_snn_core.data_standardization import (
    prepare_source_units,
    prepare_training_and_evaluation,
)
from rat_snn_core.evaluation_metrics import trial_metrics
from rat_snn_core.evaluation_protocols import (
    personalized_partitions,
    personalized_source_pool,
    source_inner_loso_folds,
)
from rat_snn_core.settings import DATASETS, TRAINING_BUDGETS
from rat_snn_core.training_personalization import (
    copy_pretrained_state,
    make_optimizer,
    optimization_step,
    seed_random_generators,
    validation_objective,
)
from rat_snn_core.trial_batch_sampling import SourceTrialSampler, TargetTrialSampler
from rat_snn_core.trial_logit_fusion import (
    fuse_trial_logits,
    predict_trial_logits,
    select_fusion,
)
from server_io import atomic_json, jsonable

from .sensitivity import current

# Components are trained once; unaffected branches are reused by the other variants.
COMPONENTS = {
    "g_noreh": ("global", "full"),
    "r_noreh": ("regional", "full"),
    "g_full": ("global", "full"),
    "r_full": ("regional", "full"),
    "g_no_band": ("global", "without_band_recalibration"),
    "r_no_centering": ("regional", "without_centering"),
    "r_no_dasm": ("regional", "without_dasm"),
    "g_fixed_lif": ("global", "fixed_lif"),
    "r_fixed_lif": ("regional", "fixed_lif"),
}
CORE_COMPONENTS = ("g_full", "r_full", "g_fixed_lif", "r_fixed_lif")
VARIANT_BRANCHES = {
    "S1": ("g_noreh", "r_noreh"),
    "S0": ("g_scratch", "r_scratch"),
    "S0_fixed": ("g_fixed", "r_fixed"),
    "full_fusion": ("g_full", "r_full"),
    "without_band_recalibration": ("g_no_band", "r_full"),
    "without_centering": ("g_full", "r_no_centering"),
    "without_dasm": ("g_full", "r_no_dasm"),
    "fixed_lif_fusion": ("g_fixed_lif", "r_fixed_lif"),
}


def derived_seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little")


def build_component(name, classes, initialization_seed, device):
    pathway, variant = COMPONENTS[name]
    seed_random_generators(initialization_seed)
    models = build_pathways(classes, variant)
    model = models[pathway]
    del models
    return model.to(device)


def save_model(path, model, config_id, metadata, statistics=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "rat_ablation_v1",
        "config_id": config_id,
        "model_state": copy_pretrained_state(model),
        "metadata_json": json.dumps(jsonable(metadata), sort_keys=True),
    }
    if statistics is not None:
        payload["standardizer"] = {
            "mean": torch.as_tensor(statistics.mean),
            "std": torch.as_tensor(statistics.std),
            "epsilon": statistics.epsilon,
            "clip": statistics.clip,
        }
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def read_json(path, config_id):
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record.get("config_id") != config_id:
        raise ValueError(f"Configuration mismatch in {path}")
    return record


def restore_model(path, model, config_id):
    p = torch.load(path, map_location="cpu", weights_only=True)
    if p["config_id"] != config_id:
        raise ValueError(f"Configuration mismatch in {path}")
    model.load_state_dict(p["model_state"], strict=True)
    return json.loads(p["metadata_json"])


def ids(trials):
    return [t.identity for t in trials]


def assert_disjoint(training, evaluation):
    if set(ids(training)) & set(ids(evaluation)):
        raise ValueError("Training and evaluation trials overlap")


def fixed_train(
    model, training, pathway, classes, seed, device, epochs, source=None, steps=None, replay_enabled=True
):
    """Separate RNG streams; never supplies validation or test labels to updates."""
    seed_random_generators(seed)
    optimizer = make_optimizer(model, pathway, adaptation=source is not None)
    source_sampler = SourceTrialSampler(
        source if source is not None else training,
        classes,
        np.random.default_rng(derived_seed(seed, "source")),
    )
    target_sampler = (
        TargetTrialSampler(training, classes, np.random.default_rng(derived_seed(seed, "target")))
        if source is not None
        else None
    )
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        losses = []
        if target_sampler is None:
            batches = ((b, None) for b in source_sampler.pretraining_epoch(pathway, steps))
        else:
            batches = target_sampler.adaptation_epoch(
                source_sampler if replay_enabled and current().rehearsal else None, steps
            )
        for target, replay in batches:
            if target_sampler is not None:
                seed_random_generators(derived_seed(seed, "dropout", step))
                step += 1
            losses.append(
                optimization_step(
                    model,
                    optimizer,
                    target.to(device),
                    pathway,
                    replay.to(device) if replay is not None else None,
                )
            )
        if not losses:
            raise ValueError("Training stage produced no updates")
        history.append({"epoch": epoch, "loss": float(np.mean(losses))})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"      epoch={epoch}/{epochs} loss={history[-1]['loss']:.5f}", flush=True)
    return history


def validation_train(
    model,
    training,
    validation,
    pathway,
    classes,
    seed,
    device,
    max_epochs=100,
    patience=30,
    steps=None,
    use_best=True,
):
    """Main LOSO retains the stopping epoch. The ablation restores the best epoch."""
    seed_random_generators(seed)
    optimizer = make_optimizer(model, pathway)
    sampler = SourceTrialSampler(training, classes, np.random.default_rng(derived_seed(seed, "source")))
    best_loss, best_epoch, best_state, stale, history = math.inf, 0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        losses = [
            optimization_step(model, optimizer, b.to(device), pathway)
            for b in sampler.pretraining_epoch(pathway, steps)
        ]
        loss = validation_objective(model, validation, pathway, device)
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation_loss": loss})
        if loss < best_loss:
            best_loss, best_epoch, stale = loss, epoch, 0
            best_state = copy_pretrained_state(model)
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == max_epochs:
            print(f"      epoch={epoch}/{max_epochs} val={loss:.5f} best_epoch={best_epoch}", flush=True)
        if stale >= patience:
            break
    if use_best:
        model.load_state_dict(best_state, strict=True)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "completed_epochs": len(history),
        "hit_epoch_cap": len(history) == max_epochs,
        "best_at_epoch_cap": best_epoch == max_epochs,
    }


def make_block(block_number, training_trials, test_trials, oof_ids, oof_y, oof_z, test_z):
    assert_disjoint(training_trials, test_trials)
    if len(oof_ids) != len(set(oof_ids)) or set(oof_ids) != set(ids(training_trials)):
        raise ValueError("OOF validation must cover each permitted training trial once")
    return {
        "test_block": block_number,
        "training_ids": ids(training_trials),
        "test_ids": ids(test_trials),
        "test_labels": [t.label for t in test_trials],
        "oof_ids": oof_ids,
        "oof_labels": oof_y,
        "oof_logits": np.asarray(oof_z),
        "test_logits": np.asarray(test_z),
    }


def personalized_components(
    dataset, trials, subject, session, seed, device, work, config_id, names, test_budget=None
):
    classes = DATASETS[dataset].classes
    source = personalized_source_pool(trials, subject, session)
    if any(t.subject == subject or t.session == session for t in source):
        raise AssertionError("Invalid personalized source pool")
    source_windows, _ = prepare_source_units(source)
    target = [t for t in trials if (t.subject, t.session) == (subject, session)]
    partitions = personalized_partitions(dataset, target)
    # Preprocessing is shared across components within each unit, not across folds.
    prepared = [
        (
            p,
            [(a, v, *prepare_training_and_evaluation(a, v)[:2]) for a, v in p.validation_folds],
            prepare_training_and_evaluation(p.training, p.testing),
        )
        for p in partitions
    ]
    results = {}
    steps = test_budget.get("steps") if test_budget else None
    for name in names:
        directory = work / name
        path = directory / "result.json"
        done = read_json(path, config_id)
        if done is not None:
            for b in done["blocks"]:
                if not (directory / f"block{b['test_block'] or 0}.pt").is_file():
                    raise ValueError(f"Missing final checkpoint: {directory}")
            results[name] = done
            print(f"  SKIP component {name}", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        pathway, _ = COMPONENTS[name]
        init_seed = derived_seed(seed, subject, session, "initialization", pathway)
        model = build_component(name, classes, init_seed, device)
        params = parameter_counts(model)
        print(f"  COMPONENT {name}: parameters={params}", flush=True)
        replay_enabled = not name.endswith("_noreh")
        source_path = (directory if replay_enabled else work / (name[0] + "_full")) / "source.pt"
        if source_path.is_file():
            restore_model(source_path, model, config_id)
        else:
            epochs = (
                test_budget.get("pretrain_epochs", 1)
                if test_budget
                else TRAINING_BUDGETS[pathway].pretraining_epochs
            )
            h = fixed_train(
                model,
                source_windows,
                pathway,
                classes,
                derived_seed(seed, subject, session, "pretrain", pathway),
                device,
                epochs,
                steps=steps,
            )
            save_model(
                source_path,
                model,
                config_id,
                {"component": name, "source_ids": ids(source), "history": h},
            )
        pretrained = copy_pretrained_state(model)
        blocks = []
        epochs = (
            test_budget.get("adapt_epochs", 1)
            if test_budget
            else TRAINING_BUDGETS[pathway].adaptation_epochs
        )
        for p, folds, final_data in prepared:
            block_name = f"block{p.test_block or 0}"
            block_path = directory / f"{block_name}.json"
            saved = read_json(block_path, config_id)
            if saved is not None:
                if not (directory / f"{block_name}.pt").is_file():
                    raise ValueError("Saved test block has no model checkpoint")
                blocks.append(saved)
                continue
            oof_ids, oof_y, oof_z = [], [], []
            for fold_index, (a, v, aw, vw) in enumerate(folds, 1):
                fold_path = directory / f"{block_name}_fold{fold_index}.json"
                report = read_json(fold_path, config_id)
                if report is None:
                    print(f"    {block_name} fold={fold_index}", flush=True)
                    model.load_state_dict(pretrained, strict=True)
                    h = fixed_train(
                        model,
                        aw,
                        pathway,
                        classes,
                        derived_seed(seed, subject, session, p.test_block, fold_index, "adapt", pathway),
                        device,
                        epochs,
                        source_windows,
                        steps,
                        replay_enabled,
                    )
                    report = {
                        "config_id": config_id,
                        "training_ids": ids(a),
                        "validation_ids": ids(v),
                        "labels": [t.label for t in v],
                        "logits": predict_trial_logits(model, vw, device),
                        "history": h,
                    }
                    atomic_json(fold_path, report)
                oof_ids.extend(tuple(x) for x in report["validation_ids"])
                oof_y.extend(report["labels"])
                oof_z.extend(report["logits"])
            aw, tw, statistics = final_data
            model.load_state_dict(pretrained, strict=True)
            h = fixed_train(
                model,
                aw,
                pathway,
                classes,
                derived_seed(seed, subject, session, p.test_block, "final", pathway),
                device,
                epochs,
                source_windows,
                steps,
                replay_enabled,
            )
            test_z = predict_trial_logits(model, tw, device)
            save_model(
                directory / f"{block_name}.pt",
                model,
                config_id,
                {
                    "component": name,
                    "pathway": pathway,
                    "initialization_seed": init_seed,
                    "history": h,
                    "training_ids": ids(p.training),
                    "test_ids": ids(p.testing),
                },
                statistics,
            )
            report = make_block(p.test_block, p.training, p.testing, oof_ids, oof_y, oof_z, test_z)
            report["config_id"] = config_id
            atomic_json(block_path, report)
            blocks.append(report)
        result = {"config_id": config_id, "component": name, "parameters": params, "blocks": blocks}
        atomic_json(path, result)
        results[name] = jsonable(result)
        del model
    return results


def loso_components(
    dataset,
    trials,
    subject,
    session,
    seed,
    device,
    work,
    config_id,
    names,
    test_budget=None,
    use_best=True,
):
    classes = DATASETS[dataset].classes
    source = [t for t in trials if t.session == session and t.subject != subject]
    test = [t for t in trials if t.session == session and t.subject == subject]
    assert_disjoint(source, test)
    if len({t.subject for t in source}) != DATASETS[dataset].subjects - 1:
        raise ValueError("Incomplete outer LOSO source set")
    all_folds = list(source_inner_loso_folds(source))
    steps = test_budget.get("steps") if test_budget else None
    max_epochs = test_budget.get("max_epochs", 1) if test_budget else 100
    patience = test_budget.get("patience", 1) if test_budget else 30
    existing = {name: read_json(work / name / "result.json", config_id) for name in names}
    for name, done in existing.items():
        if done is not None and not (work / name / "outer.pt").is_file():
            raise ValueError(f"Missing final checkpoint for {name}")
    active = [name for name in names if existing[name] is None]
    for fold_index, (training, validation) in enumerate(all_folds, 1):
        pending = [
            name
            for name in active
            if read_json(work / name / f"inner{fold_index}.json", config_id) is None
        ]
        if not pending:
            continue
        assert_disjoint(training, validation)
        if any(t.subject == subject for t in (*training, *validation)):
            raise AssertionError("Outer-test subject leaked into inner selection")
        train_w, validation_w, statistics = prepare_training_and_evaluation(training, validation)
        for name in pending:
            pathway, _ = COMPONENTS[name]
            print(f"  INNER {fold_index}/{len(all_folds)} component={name}", flush=True)
            init_seed = derived_seed(seed, subject, session, fold_index, "initialization", pathway)
            model = build_component(name, classes, init_seed, device)
            report = validation_train(
                model,
                train_w,
                validation_w,
                pathway,
                classes,
                derived_seed(seed, subject, session, fold_index, "train", pathway),
                device,
                max_epochs,
                patience,
                steps,
                use_best,
            )
            report.update(
                {
                    "config_id": config_id,
                    "training_ids": ids(training),
                    "validation_ids": ids(validation),
                    "labels": [t.label for t in validation],
                    "logits": predict_trial_logits(model, validation_w, device),
                    "standardizer": asdict(statistics),
                }
            )
            save_model(
                work / name / f"inner{fold_index}_selected.pt",
                model,
                config_id,
                {
                    "component": name,
                    "best_epoch": report["best_epoch"],
                    "selected_epoch": report["best_epoch" if use_best else "completed_epochs"],
                    "training_ids": ids(training),
                    "validation_ids": ids(validation),
                },
                statistics,
            )
            atomic_json(work / name / f"inner{fold_index}.json", report)
            del model
    if not active:
        return existing
    train_w, test_w, statistics = prepare_training_and_evaluation(source, test)
    for name in active:
        pathway, _ = COMPONENTS[name]
        fold_reports = [
            read_json(work / name / f"inner{i}.json", config_id) for i in range(1, len(all_folds) + 1)
        ]
        field = "best_epoch" if use_best else "completed_epochs"
        epochs = math.ceil(np.median([r[field] for r in fold_reports]))
        init_seed = derived_seed(seed, subject, session, "final_initialization", pathway)
        model = build_component(name, classes, init_seed, device)
        print(f"  FINAL component={name} epochs={epochs}", flush=True)
        history = fixed_train(
            model,
            train_w,
            pathway,
            classes,
            derived_seed(seed, subject, session, "final_train", pathway),
            device,
            epochs,
            steps=steps,
        )
        test_z = predict_trial_logits(model, test_w, device)
        save_model(
            work / name / "outer.pt",
            model,
            config_id,
            {
                "component": name,
                "pathway": pathway,
                "initialization_seed": init_seed,
                "history": history,
                "epochs": epochs,
                "training_ids": ids(source),
                "test_ids": ids(test),
            },
            statistics,
        )
        oof_ids = [tuple(t) for r in fold_reports for t in r["validation_ids"]]
        oof_y = [y for r in fold_reports for y in r["labels"]]
        oof_z = [z for r in fold_reports for z in r["logits"]]
        block = make_block(None, source, test, oof_ids, oof_y, oof_z, test_z)
        result = {
            "config_id": config_id,
            "component": name,
            "parameters": parameter_counts(model),
            "epochs": epochs,
            "selection": field,
            "inner_selected_epochs": [r[field] for r in fold_reports],
            "inner_best_epochs": [r["best_epoch"] for r in fold_reports],
            "inner_cap_hits": sum(r["hit_epoch_cap"] for r in fold_reports),
            "inner_best_at_cap": sum(r["best_at_epoch_cap"] for r in fold_reports),
            "blocks": [block],
        }
        atomic_json(work / name / "result.json", result)
        existing[name] = jsonable(result)
        del model
    return existing


def combine_components(components):
    """No additional training for standalone outputs or any fusion rule."""
    output, selections = {}, {}
    for name, record in components.items():
        y = [y for b in record["blocks"] for y in b["test_labels"]]
        z = np.concatenate([np.asarray(b["test_logits"]) for b in record["blocks"]])
        identities = [tuple(t) for b in record["blocks"] for t in b["test_ids"]]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicated outer-test trial")
        output[name] = trial_metrics(y, z.argmax(1), z.shape[1])
    for variant, (gn, rn) in VARIANT_BRANCHES.items():
        if gn not in components or rn not in components:
            continue
        rules = (
            ("equal_logits", "weighted_without_temperature", "temperature_scaled")
            if variant == "full_fusion"
            else ("temperature_scaled",)
        )
        for rule in rules:
            output_name = variant if rule == "temperature_scaled" else rule
            fused_labels, fused_predictions, selected = [], [], []
            gb, rb = components[gn]["blocks"], components[rn]["blocks"]
            if len(gb) != len(rb):
                raise ValueError("Branch block count mismatch")
            for g, r in zip(gb, rb):
                for key in (
                    "test_block",
                    "training_ids",
                    "test_ids",
                    "test_labels",
                    "oof_ids",
                    "oof_labels",
                ):
                    if g[key] != r[key]:
                        raise ValueError(f"Branch trial mismatch: {key}")
                parameters, validation = select_fusion(
                    np.asarray(g["oof_logits"]),
                    np.asarray(r["oof_logits"]),
                    g["oof_labels"],
                    [tuple(t) for t in g["oof_ids"]],
                    [tuple(t) for t in g["training_ids"]],
                    rule,
                )
                z = fuse_trial_logits(
                    np.asarray(g["test_logits"]), np.asarray(r["test_logits"]), parameters
                )
                fused_labels.extend(g["test_labels"])
                fused_predictions.extend(z.argmax(1).tolist())
                selected.append(
                    {
                        "test_block": g["test_block"],
                        "parameters": asdict(parameters),
                        "validation_metrics": validation,
                        "test_ids": g["test_ids"],
                        "test_labels": g["test_labels"],
                        "predictions": z.argmax(1).tolist(),
                    }
                )
            output[output_name] = trial_metrics(fused_labels, fused_predictions, z.shape[1])
            selections[output_name] = selected
    return output, selections
