"""Optional CPU integration check with generated data and a disposable cache."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from rat_snn_core.report import validate_record
from rat_snn_core.studies import PLAN, compute
from server_io import jsonable
from test_protocols import synthetic


def main():
    torch.set_num_threads(1)
    dataset, unit, signature = "SEED-V", (1, 1, 0), "synthetic-only"
    trials = synthetic(dataset)
    with TemporaryDirectory(prefix="rat-snn-test-") as directory:
        records = {}
        for study in PLAN:
            result = compute(study, dataset, trials, unit, "cpu", Path(directory), signature)
            result.update(study=study, dataset=dataset, unit=unit, signature=signature)
            record = json.loads(json.dumps(jsonable(result), allow_nan=False))
            validate_record(record, study, dataset, unit, signature)
            records[study] = record
            print("PASS", study, flush=True)
        ref = records["personalized"]["fusions"]["full_fusion"]
        for study, name in [
            ("ablation", "full_fusion"),
            ("transfer", "S2"),
            ("sensitivity", "base"),
        ]:
            if records[study]["fusions"][name] != ref:
                raise AssertionError(f"Reference mismatch in {study}")
        print("PASS shared reference. Synthetic scores are discarded.")


if __name__ == "__main__":
    main()
