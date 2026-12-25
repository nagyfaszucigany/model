import argparse
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

REVISION = "94630fe30dad47192a8546eb75f094926d47e155"
CHECKSUM = "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660"
URL = f"https://huggingface.co/datasets/tau/commonsense_qa/resolve/{REVISION}/data/validation-00000-of-00001.parquet"


def read_records(path):
    return np.fromfile(path, dtype="<u2").reshape(-1, 8)


def prepare(folder, encoder):
    import pyarrow.parquet as pq

    path = folder / "csqa.parquet"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Invalid CommonsenseQA validation file")
    qa = pq.read_table(path).to_pylist()
    pairs = [json.loads(line) for line in (folder / "test.jsonl").read_text().splitlines()]
    records = read_records(folder / "test.bin")
    starts = np.flatnonzero(records[:, 5] == 0)
    first = np.flatnonzero(np.diff(records[:, 6].astype(int), prepend=0) == 1)
    if len(qa) != 1221 or len(starts) != len(pairs) or len(first) != len(starts) or len(starts) % 2:
        raise ValueError("Unexpected validation set size")
    sorted_indices = np.argsort(first - starts, kind="stable")
    swapped = np.empty_like(sorted_indices)
    swapped[sorted_indices] = sorted_indices.reshape(-1, 2)[:, ::-1].ravel()
    mismatch = [(pairs[j]["question"], pairs[i]["answer"]) for i, j in enumerate(swapped)]
    candidates = [(row["question"], text) for row in qa for text in row["choices"]["text"]]
    if len(candidates) != len(qa) * 5:
        raise ValueError("Expected five choices per question")
    neutral = [("What is the answer?", a) for q, a in candidates]
    labels = [r["choices"]["label"].index(r["answerKey"]) for r in qa]
    np.save(folder / "labels.npy", np.array(labels))
    dest = folder / "benchmark.bin"
    with dest.open("wb") as target:
        raw = "".join(
            json.dumps({"question": q, "answer": a}) + "\n"
            for q, a in mismatch + candidates + neutral
        )
        subprocess.run(
            [encoder, folder / "mgt.vocab", "pairs"], input=raw.encode(), stdout=target, check=True
        )
    bench = read_records(dest)
    original = records[records[:, 6] == 1, 4]
    new = bench[bench[:, 6] == 1, 4]
    if not np.array_equal(new[: len(original)], original):
        raise ValueError("Swapping questions changed answer tokens")
    rest = new[len(original) :]
    if not np.array_equal(*np.split(rest, 2)):
        raise ValueError("Inconsistent multiple choice tokenization")
    print(
        "benchmark",
        len(bench),
        "max_position",
        int(bench[:, 5].max()),
        "sha256",
        hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


def bootstrap(values, weights):
    rng = np.random.default_rng(42)
    draws = np.empty(5000)
    for begin in range(0, len(draws), 100):
        indices = rng.integers(0, len(weights), size=(100, len(weights)))
        draws[begin : begin + 100] = values[indices].sum(axis=1) / weights[indices].sum(axis=1)
    return [float(v) for v in np.quantile(draws, (0.025, 0.975))]


def report(folder):
    records = read_records(folder / "test.bin")
    mask = records[:, 6] == 1
    truth = records[mask, 4]
    prev = records[mask, 0]
    starts = np.r_[0, np.flatnonzero(truth == 3)[:-1] + 1]
    lengths = np.diff(np.r_[starts, len(truth)])
    if len(starts) != int((truth == 3).sum()) or lengths.sum() != len(truth):
        raise ValueError("Invalid document boundaries")
    tokens = [bytes.fromhex(t) for t in (folder / "tokens.hex").read_text().splitlines()]
    content = np.array([any(c.isalnum() for c in t.decode(errors="ignore")) for t in tokens])
    content[:4] = False
    baseline = np.fromfile(folder / "baseline.bin", dtype="<u2").reshape(-1, 5)
    predictions = np.fromfile(folder / "pred.bin", dtype="<i4")[mask]
    scored = np.fromfile(folder / "correct.pred", dtype="<i4")[mask]
    swapped = read_records(folder / "benchmark.bin")
    alternate = swapped[:, 6] == 1
    alt_truth = swapped[alternate, 4]
    mismatched = np.fromfile(folder / "alternate.pred", dtype="<i4")[alternate][: len(truth)]
    nll = np.fromfile(folder / "correct.pred.nll", dtype="<f4")[mask].astype(float)
    other = np.fromfile(folder / "alternate.pred.nll", dtype="<f4")[alternate].astype(float)
    if (
        not np.array_equal(alt_truth[: len(truth)], truth)
        or not np.isfinite(nll).all()
        or not np.isfinite(other).all()
    ):
        raise ValueError("Invalid evaluation data")
    freq = baseline[prev]
    first = np.arange(len(truth)) - starts.repeat(lengths)
    results = {"pairs": len(starts), "rescoring_disagreements": int((scored != predictions).sum())}
    overlap_file = folder / "overlap.json"
    audit = json.loads(overlap_file.read_text()) if overlap_file.exists() else None
    extra = {}
    if audit is not None:
        if audit["test_pairs"] != len(starts):
            raise ValueError("Audit and test set differ")
        clean = ~np.isin(np.arange(len(starts)), audit["test_matches"])
        results["no_exact_match_pairs"] = int(clean.sum())
        extra["no_exact_match"] = clean.repeat(lengths)
    for key, subset in {
        "all": np.ones_like(truth, dtype=bool),
        "alphanumeric": content[truth],
        "first_32": first < 32,
        "after_128": first >= 128,
        "eos": truth == 3,
        **extra,
    }.items():
        target = truth[subset]
        values = {"positions": len(target)}
        for name, pred in {
            "model": predictions,
            "mismatched": mismatched,
            "bigram": freq[:, 0],
        }.items():
            values[name] = float((pred[subset] == target).mean())
        values.update(
            unigram=float((target == baseline[-1, 0]).mean()),
            bigram_top5=float((freq[subset] == target[:, None]).any(axis=1).mean()),
            nll=float(nll[subset].mean()),
            perplexity=float(np.exp(nll[subset].mean())),
            mismatched_nll=float(other[: len(truth)][subset].mean()),
        )
        results[key] = values
    diff = (predictions == truth).astype(float) - (freq[:, 0] == truth)
    results["model_minus_bigram_95ci"] = bootstrap(np.add.reduceat(diff, starts), lengths)
    gain = other[: len(truth)] - nll
    results["mismatched_minus_true_nll_95ci"] = bootstrap(np.add.reduceat(gain, starts), lengths)
    labels = np.load(folder / "labels.npy")
    scores = other[len(truth) :]
    boundaries = np.flatnonzero(alt_truth[len(truth) :] == 3)
    begin = np.r_[0, boundaries[:-1] + 1]
    if len(begin) != len(labels) * 10 or np.any(boundaries <= begin):
        raise ValueError("Bad candidate boundaries")
    scores[boundaries] = 0
    totals = np.add.reduceat(scores, begin)
    conditional, neutral = (totals / (boundaries - begin)).reshape(2, len(labels), 5)
    for name, value in (
        ("commonsenseQA", conditional),
        ("commonsenseQA_calibrated", conditional - neutral),
    ):
        right = value.argmin(axis=1) == labels
        selections = {name: np.ones(len(labels), dtype=bool)}
        if audit is not None:
            if len(labels) != audit["commonsense_questions"]:
                raise ValueError("Audit and CommonsenseQA differ")
            selections[name + "_no_exact_match"] = ~np.isin(
                np.arange(len(labels)), audit["commonsense_substring_matches"]
            )
        ties = (value == value.min(axis=1)[:, None]).sum(axis=1) > 1
        for key, selected in selections.items():
            outcomes = right[selected]
            results[key] = {
                "correct": int(outcomes.sum()),
                "questions": len(outcomes),
                "accuracy": float(outcomes.mean()),
                "chance": 0.2,
                "ci95": bootstrap(outcomes, np.ones_like(outcomes, dtype=int)),
                "ties": int(ties[selected].sum()),
            }
    text = json.dumps(results, indent=2, allow_nan=False)
    (folder / "metrics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "report"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--encoder", type=Path, default=Path("zig-out/bin/jaide-dialogue"))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.folder, args.encoder)
    else:
        report(args.folder)
