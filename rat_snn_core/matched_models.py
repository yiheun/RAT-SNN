"""Controlled spatial representations with one common temporal layer.

This diagnostic is separate from the original heterogeneous RAT-SNN architecture.
DE means standardized differential-entropy features, not raw EEG signals.
"""

from contextlib import contextmanager

import torch
from torch import nn

from rat_snn_core.regional_pathway import (
    BandwiseEncoder,
    CenteredBilateralRepresentation,
)
from rat_snn_core.spiking_neurons import RegionalPLIF

REPRESENTATIONS = ("de", "centered", "centered_dasm")
ENCODERS = ("plif", "gru")
CONDITIONS = tuple(f"{e}_{r}" for e in ENCODERS for r in REPRESENTATIONS)
OUTPUTS = (*CONDITIONS, "plif_fused", "gru_fused")


@contextmanager
def seeded(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


class MatchedModel(nn.Module):
    def __init__(self, classes, representation, temporal, seed=0):
        super().__init__()
        if representation not in REPRESENTATIONS or temporal not in ENCODERS:
            raise ValueError("Unknown controlled condition")
        self.classes, self.representation, self.temporal_kind = classes, representation, temporal
        self.transform = CenteredBilateralRepresentation(
            centering=representation != "de", bilateral_differences=representation == "centered_dasm"
        )
        # Independent seeds keep common layers identically initialized despite different input sizes.
        with seeded(seed):
            self.adapter = BandwiseEncoder(89 if representation == "centered_dasm" else 62)
        with seeded(seed + 1):
            nn.init.kaiming_uniform_(self.adapter.fusion.weight, a=5**0.5)
            nn.init.uniform_(self.adapter.fusion.bias, -(40**-0.5), 40**-0.5)
        with seeded(seed + 2):
            self.temporal = RegionalPLIF(64) if temporal == "plif" else nn.GRU(64, 64, batch_first=True)
        with seeded(seed + 3):
            self.classifier = nn.Linear(64, classes)
            nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (4, 62, 5):
            raise ValueError("Expected standardized DE [B,4,62,5]")
        current = self.adapter(self.transform(x))
        sequence, _ = self.temporal(current)
        return self.classifier(sequence.mean(1))

    def specification(self):
        return {
            "classes": self.classes,
            "representation": self.representation,
            "temporal": self.temporal_kind,
            "window_length": 4,
            "spatial_dim_per_band": 89 if self.representation == "centered_dasm" else 62,
            "band_projection_dim": 8,
            "hidden_dim": 64,
            "temporal_layers": 1,
            "dropout": 0,
            "pooling": "temporal mean of spikes (PLIF) or hidden states (GRU)",
            "parameters": sum(p.numel() for p in self.parameters()),
            "adapter_parameters": sum(p.numel() for p in self.adapter.parameters()),
            "temporal_parameters": sum(p.numel() for p in self.temporal.parameters()),
            "classifier_parameters": sum(p.numel() for p in self.classifier.parameters()),
        }


def build(condition, classes, seed=0):
    temporal, representation = condition.split("_", 1)
    return MatchedModel(classes, representation, temporal, seed)
