import argparse
import json
from pathlib import Path

import numpy as np


def compare(folder):
    config = json.loads((folder / "config.json").read_text())
    per_source = config["source"]["test_per_source"]
    records = np.fromfile(folder / "adapt-test.bin", dtype="<u2").reshape(-1, 8)
    documents = np.cumsum(records[:, 5] == 0) - 1
    if documents[-1] + 1 != 4 * per_source:
        raise ValueError("Unexpected validation set size")
    results = {}
    for i, group in enumerate(("hu", "en", "chat", "short", "all")):
        mask = records[:, 6] == 1
        if group != "all":
            mask &= documents // per_source == i
        labels = records[mask, 4]
        starts = np.r_[0, np.flatnonzero(labels == 3)[:-1] + 1]
        if len(starts) != (4 if group == "all" else 1) * per_source:
            raise ValueError("Unexpected answer count")
        result = {"answers": len(starts), "tokens": int(mask.sum())}
        for phase in ("before", "after"):
            guesses = np.fromfile(folder / (phase + ".pred"), dtype="<i4")[mask]
            nll = np.fromfile(folder / (phase + ".pred.nll"), dtype="<f4")[mask].astype(float)
            correct = guesses == labels
            result[phase] = {
                "nll": float(nll.mean()),
                "top1": float(correct.mean()),
                "exact_including_eos": int(np.logical_and.reduceat(correct, starts).sum()),
            }
        results[group] = result
    text = json.dumps(results, indent=2, allow_nan=False)
    (folder / "transfer.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
