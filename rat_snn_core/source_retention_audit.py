"""Source trials held out before standardization, fitting and replay."""

import numpy as np

from .components import build_component, ids, restore_model
from .data_standardization import prepare_source_units, prepare_window_trials
from .evaluation_metrics import trial_metrics
from .trial_logit_fusion import (
    FusionParameters,
    fuse_trial_logits,
    predict_trial_logits,
)


def split_source(trials, classes):
    """Prespecified: last chronological trial of each class in every source unit is audit."""
    fit, audit = [], []
    for subject, session in sorted({(t.subject, t.session) for t in trials}):
        for label in range(classes):
            pool = sorted(
                [t for t in trials if (t.subject, t.session, t.label) == (subject, session, label)],
                key=lambda t: t.trial,
            )
            if len(pool) < 2:
                raise ValueError("Need at least two trials per class per source unit")
            fit.extend(pool[:-1])
            audit.append(pool[-1])
    if {t.identity for t in fit} & {t.identity for t in audit}:
        raise AssertionError("Source split overlap")
    return fit, audit


def evaluate_audit(fit, held_out, selections, work, config_id, classes, device):
    """Use each block's target-validation rule for both source measurements."""
    _, stats = prepare_source_units(fit)
    windows = [prepare_window_trials([t], stats[t.subject, t.session])[0] for t in held_out]
    labels = [t.label for t in windows]
    before = {}
    models = {}
    for prefix in ("g", "r"):
        key = prefix + "_full"
        model = build_component(key, classes, 0, device)
        restore_model(work / key / "source.pt", model, config_id)
        before[prefix] = predict_trial_logits(model, windows, device)
        models[prefix] = model
    changes = {}
    records = []
    for condition, suffix in [("S1", "_noreh"), ("full_fusion", "_full")]:
        for b in selections[condition]:
            params = FusionParameters(**b["parameters"])
            after = {}
            for prefix, model in models.items():
                name = prefix + suffix
                path = work / name / f"block{b['test_block'] or 0}.pt"
                restore_model(path, model, config_id)
                after[prefix] = predict_trial_logits(model, windows, device)

            def outputs(pair):
                return {
                    "global": pair["g"],
                    "regional": pair["r"],
                    "fused": fuse_trial_logits(pair["g"], pair["r"], params),
                }

            pre, post = outputs(before), outputs(after)
            for branch in pre:
                predictions = [z.argmax(1) for z in (pre[branch], post[branch])]
                a, c = [trial_metrics(labels, y, classes)["accuracy"] for y in predictions]
                name = ("S1" if suffix == "_noreh" else "S2") + "_" + branch
                changes.setdefault(name, []).append((a, c, c - a))
                records.append(
                    dict(
                        condition=name,
                        block=b["test_block"],
                        parameters=params,
                        predictions_before=predictions[0],
                        predictions_after=predictions[1],
                    )
                )
    scores = {
        k: dict(zip(("before", "after", "change"), np.mean(v, axis=0))) for k, v in changes.items()
    }
    return dict(ids=ids(held_out), fit_ids=ids(fit), labels=labels, blocks=records, scores=scores)
