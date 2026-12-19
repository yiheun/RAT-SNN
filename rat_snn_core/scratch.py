"""Validation-selected and fixed target-only baselines."""

import math

import numpy as np

from .components import (
    DATASETS,
    TRAINING_BUDGETS,
    SourceTrialSampler,
    TargetTrialSampler,
    build_component,
    copy_pretrained_state,
    derived_seed,
    make_block,
    make_optimizer,
    optimization_step,
    personalized_partitions,
    predict_trial_logits,
    prepare_training_and_evaluation,
    seed_random_generators,
    validation_objective,
)


def train_target(
    model,
    state,
    training,
    pathway,
    classes,
    seed,
    device,
    epochs,
    source=None,
    validation=None,
    scratch=None,
    capture_epochs=(),
):
    """Independent target/replay RNGs; target dropout draws match S1 and S2.

    With validation, restore its lowest-loss checkpoint and return best validation
    logits. Without validation, capture the prescribed final epochs. Test trials
    are never passed to this function.
    """
    model.load_state_dict(state, strict=True)
    optimizer = make_optimizer(model, pathway, adaptation=True)
    if scratch is not None:
        for group in optimizer.param_groups:
            group["lr"] = scratch["learning_rate"]
    target_sampler = TargetTrialSampler(
        training, classes, np.random.default_rng(derived_seed(seed, "target"))
    )
    replay_sampler = (
        SourceTrialSampler(source, classes, np.random.default_rng(derived_seed(seed, "replay")))
        if source is not None
        else None
    )
    history, snapshots = [], {}
    best_loss, best_epoch, best_state, best_logits, stale, step = math.inf, 0, None, None, 0, 0
    for epoch in range(1, epochs + 1):
        losses = []
        for target, replay in target_sampler.adaptation_epoch(replay_sampler):
            seed_random_generators(derived_seed(seed, "dropout", step))
            losses.append(
                optimization_step(
                    model,
                    optimizer,
                    target.to(device),
                    pathway,
                    replay.to(device) if replay is not None else None,
                )
            )
            step += 1
        row = {"epoch": epoch, "training_loss": float(np.mean(losses))}
        if epoch in capture_epochs:
            snapshots[epoch] = copy_pretrained_state(model)
        if validation is not None:
            loss = validation_objective(model, validation, pathway, device)
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite validation loss")
            row["validation_loss"] = loss
            if loss < best_loss:
                best_loss, best_epoch, stale = loss, epoch, 0
                best_state = copy_pretrained_state(model)
                best_logits = predict_trial_logits(model, validation, device)
            else:
                stale += 1
        history.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"      {pathway} epoch={epoch}/{epochs} loss={row['training_loss']:.5f}"
                + (
                    f" val={row['validation_loss']:.5f} best_epoch={best_epoch}"
                    if validation is not None
                    else ""
                ),
                flush=True,
            )
        if validation is not None and epoch >= scratch["min_epochs"] and stale >= scratch["patience"]:
            break
    if validation is not None:
        model.load_state_dict(best_state, strict=True)
    return {
        "history": history,
        "snapshots": snapshots,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss if validation is not None else None,
        "best_validation_logits": best_logits,
        "completed_epochs": len(history),
        "hit_epoch_cap": validation is not None and len(history) == epochs,
        "best_at_epoch_cap": validation is not None and best_epoch == epochs,
    }


def scratch_components(dataset, trials, subject, session, seed, device):
    """Two duration policies share the same target-only trajectories."""
    scratch = dict(learning_rate=3e-4, min_epochs=12, max_epochs=100, patience=20)
    classes = DATASETS[dataset].classes
    target = [t for t in trials if (t.subject, t.session) == (subject, session)]
    result = {}
    for pathway, prefix in [("global", "g"), ("regional", "r")]:
        model = build_component(
            prefix + "_full",
            classes,
            derived_seed(seed, subject, session, "initialization", pathway),
            device,
        )
        initial = copy_pretrained_state(model)
        schedule = TRAINING_BUDGETS[pathway].adaptation_epochs
        blocks = {"scratch": [], "fixed": []}
        for p in personalized_partitions(dataset, target):
            val_logits = {k: [] for k in blocks}
            val_ids = []
            labels = []
            best = []
            for i, (adapt, validation) in enumerate(p.validation_folds, 1):
                train, val, _ = prepare_training_and_evaluation(adapt, validation)
                stage = derived_seed(seed, subject, session, p.test_block, i, "adapt", pathway)
                info = train_target(
                    model,
                    initial,
                    train,
                    pathway,
                    classes,
                    stage,
                    device,
                    100,
                    validation=val,
                    scratch=scratch,
                    capture_epochs=(schedule,),
                )
                best.append(info["best_epoch"])
                val_ids.extend(t.identity for t in val)
                labels.extend(t.label for t in val)
                val_logits["scratch"].append(info["best_validation_logits"])
                model.load_state_dict(info["snapshots"][schedule])
                val_logits["fixed"].append(predict_trial_logits(model, val, device))
            durations = {"scratch": math.ceil(np.median(best)), "fixed": schedule}
            train, test, _ = prepare_training_and_evaluation(p.training, p.testing)
            stage = derived_seed(seed, subject, session, p.test_block, "final", pathway)
            info = train_target(
                model,
                initial,
                train,
                pathway,
                classes,
                stage,
                device,
                max(durations.values()),
                scratch=scratch,
                capture_epochs=tuple(durations.values()),
            )
            for key, n in durations.items():
                model.load_state_dict(info["snapshots"][n])
                b = make_block(
                    p.test_block,
                    p.training,
                    p.testing,
                    val_ids,
                    labels,
                    np.concatenate(val_logits[key]),
                    predict_trial_logits(model, test, device),
                )
                b.update(epochs=n, inner_best=best)
                blocks[key].append(b)
        for key, rows in blocks.items():
            result[prefix + "_" + key] = {"blocks": rows}
    return result
