#!/usr/bin/env python3
"""Real archive conversion/inference and invalid-label/shape checks."""
import argparse
import json
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rat_snn_core.component_ablations import build_pathways
from rat_snn_core.data_standardization import prepare_training_and_evaluation
from rat_snn_core.evaluation_protocols import personalized_partitions
from rat_snn_core.trial_logit_fusion import predict_trial_logits
from seedv_native import METADATA, convert_seedv, read_subject
from server_io import load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    original = read_subject(args.sample)
    with tempfile.TemporaryDirectory(prefix="seedv-native-check-") as temp:
        root = Path(temp)
        manifest = convert_seedv(SimpleNamespace(root=args.sample, out=root/"converted"))
        _, trials, _ = load_manifest(manifest, "SEED-V")
        assert len(trials) == 45
        assert all(t.identity == row[:3] and t.label == row[3] and np.array_equal(t.frames, row[4])
                   for t, row in zip(trials, original))
        for session in (1,2,3):
            target = [t for t in trials if t.session == session]
            seen = []
            for split in personalized_partitions("SEED-V", target):
                _, test_windows, _ = prepare_training_and_evaluation(split.training, split.testing)
                for model in build_pathways(5).values():
                    logits = predict_trial_logits(model, test_windows)
                    assert logits.shape == (5,5) and np.isfinite(logits).all()
                seen.extend(t.identity for t in split.testing)
            assert len(set(seen)) == 15
        # Rebuild numeric fixtures from decoded frames; shuffled dict insertion must not reorder trials.
        data = {k: row[4].reshape(-1,310) for k,row in reversed(list(enumerate(original)))}
        labels = {k: np.full(len(v), METADATA["labels"][str(k//15+1)][k%15]) for k,v in data.items()}
        file = root/"1_123.npz"
        def dump():
            np.savez(file, data=np.bytes_(pickle.dumps(data,protocol=3)), label=np.bytes_(pickle.dumps(labels,protocol=3)))
        dump()
        restored = read_subject(file)
        assert all(np.array_equal(a[4],b[4]) for a,b in zip(restored,original))
        labels[0][0] = (labels[0][0]+1)%5
        dump()
        try:
            read_subject(file)
        except ValueError as error:
            assert "labels/count" in str(error)
        else:
            raise AssertionError("Mismatched label accepted")
        labels[0][0] = original[0][3]
        data[0] = data[0][:,:309]
        dump()
        try:
            read_subject(file)
        except ValueError as error:
            assert "310" in str(error)
        else:
            raise AssertionError("Wrong feature width accepted")
    print(json.dumps({"status":"passed", "subject": original[0][0],"sessions":3,"trials":45,
         "frame_count":sum(len(t[4]) for t in original),"min_frames":min(len(t[4]) for t in original),
         "max_frames":max(len(t[4]) for t in original),
         "checks":["all labels match supplied table", "45-trial numeric conversion round-trip",
                   "3 sessions x 3 test blocks x 2 pathways: finite CPU inference",
                   "dict insertion order independence", "wrong label/shape rejection"],
         "scope":"One real subject, inference from random models; not EEG accuracy reproduction or full-subject training"},indent=2))


if __name__ == "__main__":
    main()
