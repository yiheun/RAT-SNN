"""RAT-SNN core implementation corresponding to the finalized manuscript.

    from rat_snn_core import GlobalPathway, RegionalPathway
    global_model = GlobalPathway(n_classes=3)
    regional_model = RegionalPathway(n_classes=3)

Input: standardized float32 DE windows [batch,4,62,5]. Output: window logits.
See prepare_data.py and run.py for the paper experiments.
"""
from .data_standardization import DETrial, TrialBalancedStandardizer, WindowTrial
from .global_pathway import GlobalPathway
from .regional_pathway import RegionalPathway
from .trial_logit_fusion import FusionParameters, fuse_trial_logits, select_fusion

__all__ = ["GlobalPathway", "RegionalPathway", "DETrial", "WindowTrial",
           "TrialBalancedStandardizer", "FusionParameters", "fuse_trial_logits", "select_fusion"]
