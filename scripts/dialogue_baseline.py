from pathlib import Path

import modal

app = modal.App("jaide-dialogue-baseline")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy==2.2.6")
base = Path("/data/dense-dialogue")


@app.function(image=image, volumes={"/data": volume}, cpu=4, memory=12288, timeout=1200)
def frequencies():
    import hashlib
    import shutil

    import numpy as np

    vocab = 16384
    counts = np.zeros((vocab, vocab), dtype=np.int32)
    path = Path("/root/train.bin")
    shutil.copyfile(base / path.name, path)
    digest = hashlib.sha256()
    n = 0
    with path.open("rb") as src:
        while block := src.read(64 << 20):
            digest.update(block)
            records = np.frombuffer(block, "<u2").reshape(-1, 8)
            rows = records[records[:, 6] == 1]
            n += len(rows)
            np.add.at(counts, (rows[:, 0], rows[:, 4]), 1)
    if n == 0 or int(counts.sum()) != n or counts[:, :3].any():
        raise ValueError("Invalid assistant labels")
    marginal = counts.sum(axis=0)
    order = np.argsort(-marginal, kind="stable")[:5]
    best = np.empty((vocab, 5), dtype="<u2")
    row = np.arange(vocab)
    for k in range(5):
        col = counts.argmax(axis=1)
        empty = counts[row, col] == 0
        for fallback in order:
            take = empty & (counts[:, fallback] >= 0)
            col[take] = fallback
            empty[take] = False
        best[:, k] = col
        counts[row, col] = -1
    print(
        "train_sha256", digest.hexdigest(), "assistant_positions", n, "unigram", order, flush=True
    )
    return best.tobytes(), order.astype("<u2").tobytes()


@app.local_entrypoint()
def main(output: str = "baseline.bin"):
    conditional, unigram = frequencies.remote()
    Path(output).write_bytes(conditional + unigram)
