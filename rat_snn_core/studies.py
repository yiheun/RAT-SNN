"""Paper experiments. One full-model reference per subject, session and seed."""

import hashlib
import json
from dataclasses import asdict

from . import components as c
from . import matched, sensitivity
from . import source_retention_audit as audit
from .efficiency import firing
from .evaluation_protocols import personalized_source_pool
from .scratch import scratch_components
from .settings import DATASETS

FULL = ("g_full", "r_full")
TRANSFER = FULL + ("g_noreh", "r_noreh")
SPATIAL = tuple(k for k in c.COMPONENTS if k not in TRANSFER[2:])
BOTH = ("SEED-IV", "SEED-V")
ALL = tuple(DATASETS)
# Datasets, sessions and seed counts. Each unit pools all its test blocks.
PLAN = {
    "personalized": (ALL, 3, 10),
    "loso": (ALL, 3, 10),
    "ablation": (ALL, 3, 10),
    "loso-ablation": (BOTH, 1, 10),
    "matched": (BOTH, 3, 10),
    "sensitivity": (("SEED-V",), 1, 10),
    "transfer": (BOTH, 3, 10),
    "retention": (BOTH, 3, 10),
    "firing": (("SEED-V",), 3, 1),
}


def units(study, dataset):
    datasets, ns, nr = PLAN[study]
    if dataset not in datasets:
        raise ValueError(f"{study} supports {datasets}")
    return [
        (s, v, r)
        for r in range(nr)
        for v in range(1, ns + 1)
        for s in range(1, DATASETS[dataset].subjects + 1)
    ]


def key(unit):
    s, v, r = unit
    return f"s{s:02d}_v{v}_seed{r}"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def compute(study, dataset, trials, unit, device, cache, signature):
    subject, session, seed = unit
    args = (dataset, trials, subject, session, seed, device)

    def location(group):
        return cache / group / key(unit), digest([signature, group, unit])

    def personal(names, group="shared", data=trials):
        work, cid = location(group)
        return c.personalized_components(dataset, data, *unit, device, work, cid, names)

    def package(parts):
        scores, choices = c.combine_components(parts)
        return dict(scores=scores, fusions=choices)

    if study == "matched":
        return matched.evaluate_unit(*args, *location("matched"))
    if study in ("loso", "loso-ablation"):
        use_best = study == "loso-ablation"
        parts = c.loso_components(
            *args, *location(study), c.CORE_COMPONENTS if use_best else FULL, use_best=use_best
        )
        return package(parts)
    if study == "firing":
        personal(FULL)
        return dict(rates=firing(trials, subject, session, *location("shared"), device))
    if study == "sensitivity":
        result = {"scores": {}, "fusions": {}, "settings": {}}
        for name in sensitivity.CONDITIONS:
            with sensitivity.use(name) as h:
                parts = personal(FULL, "shared" if name == "base" else "sweep_" + name)
                values = package(parts)
                result["scores"][name] = values["scores"]["full_fusion"]
                result["fusions"][name] = values["fusions"]["full_fusion"]
                result["settings"][name] = asdict(h)
        return result
    if study == "retention":
        src = personalized_source_pool(trials, subject, session)
        fit, held = audit.split_source(src, DATASETS[dataset].classes)
        target = [t for t in trials if (t.subject, t.session) == (subject, session)]
        parts = personal(TRANSFER, "audit", fit + target)
        result = package(parts)
        result["audit"] = audit.evaluate_audit(
            fit, held, result["fusions"], *location("audit"), DATASETS[dataset].classes, device
        )
        return result
    if study == "transfer":
        parts = personal(TRANSFER)
        scratch = scratch_components(*args)
        parts.update(scratch)
        result = package(parts)
        result["scratch_epochs"] = {
            k: [dict(inner=b["inner_best"], final=b["epochs"]) for b in v["blocks"]]
            for k, v in scratch.items()
        }
        result["scores"]["S2"] = result["scores"].pop("full_fusion")
        result["fusions"]["S2"] = result["fusions"].pop("full_fusion")
        return result
    if study in ("personalized", "ablation"):
        return package(personal(SPATIAL if study == "ablation" else FULL))
    raise ValueError(study)
