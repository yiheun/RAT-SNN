"""Small deterministic regression tests. No licensed EEG files required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from prepare_data import SEED_IV_LABELS
from rat_snn_core import sensitivity
from rat_snn_core.component_ablations import build_pathways
from rat_snn_core.data_standardization import DETrial, construct_trial_windows
from rat_snn_core.efficiency import profile
from rat_snn_core.evaluation_metrics import trial_metrics
from rat_snn_core.evaluation_protocols import (
    personalized_partitions,
    personalized_source_pool,
)
from rat_snn_core.report import summarize
from rat_snn_core.settings import DATASETS
from rat_snn_core.source_retention_audit import split_source
from rat_snn_core.studies import key, units
from server_io import atomic_json


def synthetic(dataset):
    rng = np.random.default_rng(3)
    spec = DATASETS[dataset]
    return [
        DETrial(
            s,
            v,
            t,
            SEED_IV_LABELS[v][t - 1] if dataset == "SEED-IV" else (t - 1) % spec.classes,
            rng.standard_normal((8, 62, 5), dtype=np.float32),
        )
        for s in range(1, spec.subjects + 1)
        for v in range(1, 4)
        for t in range(1, spec.trials_per_session + 1)
    ]


class Protocols(unittest.TestCase):
    def test_plans(self):
        for d, n in [("SEED", 450), ("SEED-IV", 450), ("SEED-V", 480)]:
            for study in ["personalized", "loso", "ablation"]:
                self.assertEqual(len(set(units(study, d))), n)
            if d != "SEED":
                for study in ["transfer", "retention", "matched"]:
                    self.assertEqual(len(units(study, d)), n)
                self.assertEqual(len(units("loso-ablation", d)), n // 3)
        self.assertEqual(len(units("sensitivity", "SEED-V")), 160)
        self.assertEqual(len(units("firing", "SEED-V")), 48)

    def test_splits(self):
        for d, spec in DATASETS.items():
            data = synthetic(d)
            src = personalized_source_pool(data, 1, 1)
            self.assertTrue(all(t.subject != 1 and t.session != 1 for t in src))
            train, audit = split_source(src, spec.classes)
            self.assertFalse({t.identity for t in train} & {t.identity for t in audit})
            self.assertEqual(len(audit), 2 * (spec.subjects - 1) * spec.classes)
            for v in range(1, 4):
                parts = personalized_partitions(
                    d, [t for t in data if t.subject == 1 and t.session == v]
                )
                tests = []
                for p in parts:
                    oof = [t.identity for _, val in p.validation_folds for t in val]
                    self.assertCountEqual(oof, [t.identity for t in p.training])
                    self.assertFalse(set(oof) & {t.identity for t in p.testing})
                    tests.extend(t.identity for t in p.testing)
                self.assertEqual(len(set(tests)), {"SEED": 6, "SEED-IV": 8, "SEED-V": 15}[d])

    def test_windows_and_gradients(self):
        torch.set_num_threads(1)
        for option in ("T1", "base", "T8"):
            with sensitivity.use(option) as h:
                x = torch.from_numpy(construct_trial_windows(np.ones((8, 62, 5))))
                self.assertEqual(x.shape, (9 - h.window, h.window, 62, 5))
                for net in build_pathways(5).values():
                    logits = net(x)
                    self.assertTrue(torch.isfinite(logits).all())
                    logits.sum().backward()
        self.assertEqual(sensitivity.current(), sensitivity.BASE)

    def test_profile(self):
        result = profile()
        self.assertEqual(result["RAT-SNN"], dict(parameters=47394, dense_flops=365488))
        self.assertEqual(result["GRU fusion"], dict(parameters=62194, dense_flops=483776))

    def test_reporting(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dataset = "SEED"
            for s, v, i in units("personalized", dataset):
                y = [0, 1, 2] * 2
                pred = y if s != 1 else [1, 2, 0] * 2
                block = dict(
                    test_ids=[[s, v, t] for t in range(10, 16)], test_labels=y, predictions=pred
                )
                path = folder / "records" / (key((s, v, i)) + ".json")
                atomic_json(
                    path,
                    dict(
                        unit=[s, v, i],
                        dataset=dataset,
                        study="personalized",
                        signature="test",
                        scores=dict(full_fusion=trial_metrics(y, pred, 3)),
                        fusions=dict(full_fusion=[block]),
                    ),
                )
            status = summarize(folder, "personalized", dataset, "test")
            self.assertTrue(status["complete"])
            counts = np.array(json.loads((folder / "confusion.json").read_text())["counts"])
            self.assertEqual(counts.sum(), 2700)
            self.assertEqual(counts.trace(), 2520)
            path.unlink()
            self.assertFalse(summarize(folder, "personalized", dataset, "test")["complete"])
            self.assertFalse((folder / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
