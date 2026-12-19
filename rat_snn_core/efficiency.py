"""Dense matrix FLOPs, optional FP32 timing and held-out firing rates."""

import random
import time

import numpy as np
import torch
from torch import nn

from .component_ablations import build_pathways
from .components import restore_model
from .data_standardization import prepare_training_and_evaluation
from .evaluation_protocols import personalized_partitions
from .matched_models import build
from .spiking_neurons import GlobalPLIF, RegionalPLIF


def model_groups(device):
    p = build_pathways(5)
    g, r = [p[k].to(device).eval() for k in ("global", "regional")]
    gru = [build("gru_" + k, 5).to(device).eval() for k in ("de", "centered_dasm")]
    return {"Global": [g], "Regional": [r], "GRU fusion": gru, "RAT-SNN": [g, r]}


@torch.inference_mode()
def dense_flops(group, x):
    ops = []

    def count(m, inputs, out):
        if isinstance(m, nn.Linear):
            ops.append(2 * out.numel() * m.in_features)
        elif isinstance(m, nn.GRU):
            ops.append(2 * out[0].numel() * 3 * (m.input_size + m.hidden_size))

    handles = [
        m.register_forward_hook(count)
        for model in group
        for m in model.modules()
        if isinstance(m, (nn.Linear, nn.GRU))
    ]
    try:
        for m in group:
            m(x)
    finally:
        for h in handles:
            h.remove()
    return sum(ops)


@torch.inference_mode()
def profile(device="cpu", timing=False):
    torch.manual_seed(0)
    groups = model_groups(device)
    x = torch.randn(1, 4, 62, 5, device=device)
    result = {
        name: dict(
            parameters=sum(p.numel() for m in group for p in m.parameters() if p.requires_grad),
            dense_flops=dense_flops(group, x),
        )
        for name, group in groups.items()
    }
    if timing:
        sync = (
            (lambda: torch.cuda.synchronize(device))
            if torch.device(device).type == "cuda"
            else (lambda: None)
        )
        rng = random.Random(0)
        times = {k: [] for k in groups}
        for i in range(350):
            x = torch.randn_like(x)
            order = list(groups)
            rng.shuffle(order)
            for k in order:
                sync()
                start = time.perf_counter_ns()
                for model in groups[k]:
                    model(x)
                sync()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if i >= 50:
                    times[k].append(elapsed)
        for k, v in times.items():
            result[k].update(
                mean_ms=np.mean(v), sd_ms=np.std(v, ddof=1), median_ms=np.median(v), passes_ms=v
            )
    return result


@torch.inference_mode()
def firing(trials, subject, session, work, config_id, device):
    target = [t for t in trials if (t.subject, t.session) == (subject, session)]
    counts = {}
    total = 0

    def collector(key):
        def collect(module, inputs, output):
            s = output[0]
            if isinstance(module, GlobalPLIF):
                s = s.transpose(0, 1)
            counts[key] = counts.get(key, 0) + s.double().mean(2).sum(0).cpu().numpy()

        return collect

    models = build_pathways(5)
    for name, model in models.items():
        model.to(device).eval()
        layers = [m for m in model.modules() if isinstance(m, (GlobalPLIF, RegionalPLIF))]
        for i, m in enumerate(layers, 1):
            m.register_forward_hook(collector(name[0].upper() + str(i)))
    for part in personalized_partitions("SEED-V", target):
        _, test, _ = prepare_training_and_evaluation(part.training, part.testing)
        for name, model in models.items():
            restore_model(work / (name[0] + "_full") / f"block{part.test_block}.pt", model, config_id)
        for trial in test:
            total += len(trial.windows)
            for i in range(0, len(trial.windows), 256):
                x = torch.as_tensor(trial.windows[i : i + 256], device=device)
                for model in models.values():
                    model(x)
    return {
        "windows": total,
        "rates": {
            k: dict(
                mean=float(np.mean(v / total)), **{f"t{i}": float(x) for i, x in enumerate(v / total, 1)}
            )
            for k, v in counts.items()
        },
    }
