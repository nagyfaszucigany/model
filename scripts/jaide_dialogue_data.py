import concurrent.futures
import hashlib
import json
import random
import time
from pathlib import Path

import modal

app = modal.App("jaide-dialogue-data")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "pyarrow")
base = Path("/data/dense-dialogue")
repo = "HuggingFaceTB/smoltalk"


@app.function(image=image, volumes={"/data": volume}, cpu=8, memory=24576, timeout=1600)
def collect():
    import pyarrow.parquet as pq
    import requests

    base.mkdir(exist_ok=True)
    if any(
        (base / name).exists() for name in ("source.json", "train.bin", "test.bin", "mgt.vocab")
    ):
        raise FileExistsError("This volume already contains dialogue data")
    revision = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
    metadata = requests.get(
        f"https://huggingface.co/api/datasets/{repo}/revision/{revision}", timeout=60
    )
    metadata.raise_for_status()
    if metadata.json()["sha"] != revision:
        raise ValueError("Unexpected SmolTalk revision")
    files = sorted(
        a["rfilename"]
        for a in metadata.json()["siblings"]
        if a["rfilename"].startswith("data/all/") and a["rfilename"].endswith(".parquet")
    )
    paths = [s for s in files if "/test" in s] + [s for s in files if "/train" in s]
    if not any("/test" in s for s in paths) or len(paths) < 3:
        raise ValueError(files)

    def download(name):
        out = Path("/root") / Path(name).name
        for attempt in range(4):
            try:
                with requests.get(
                    f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}",
                    stream=True,
                    timeout=120,
                ) as r:
                    r.raise_for_status()
                    with out.open("wb") as target:
                        for chunk in r.iter_content(2**20):
                            target.write(chunk)
                print(name, pq.ParquetFile(out).metadata.num_rows, flush=True)
                return out
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    seen = set()
    counts = {}
    manifest = {"dataset": repo, "revision": revision, "files": paths, "counts": counts}
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for split, names in (
            ("test", [x for x in paths if "/test" in x]),
            ("train", [x for x in paths if "/train" in x]),
        ):
            items = []
            for part in pool.map(download, names):
                for batch in pq.ParquetFile(part).iter_batches(
                    batch_size=2048, columns=["messages"]
                ):
                    for msgs in batch.column(0).to_pylist():
                        turns = [
                            (m["role"], m["content"].strip()) for m in msgs if m["role"] != "system"
                        ]
                        if len(turns) < 2 or turns[0][0] != "user" or turns[1][0] != "assistant":
                            continue
                        q, a = turns[0][1], turns[1][1]
                        if not 6 <= len(q) <= 950 or not 2 <= len(a) <= 2200:
                            continue
                        key = hashlib.sha256(" ".join(q.casefold().split()).encode()).digest()
                        if key in seen:
                            continue
                        seen.add(key)
                        items.append((q, a))
                part.unlink()
            random.Random(351).shuffle(items)
            items = items[: 1024 if split == "test" else 600000]
            counts[split] = len(items)
            print(split, len(items), flush=True)
            with (base / f"{split}.jsonl").open("w") as out:
                for q, a in items:
                    out.write(
                        json.dumps(
                            {"text": f"User: {q}\nAssistant: {a}", "question": q, "answer": a},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    (base / "source.json").write_text(json.dumps(manifest, indent=2))
    volume.commit()
    print(manifest, flush=True)


@app.local_entrypoint()
def main():
    collect.remote()


def encoding_image():
    import os

    binaries = Path(os.getenv("JAIDE_BIN_DIR", "zig-out/bin"))
    result = modal.Image.debian_slim(python_version="3.11")
    for name in ("jaide-dialogue", "jaide-vocab-train"):
        result = result.add_local_file(binaries / name, f"/tools/{name}")
    return result


@app.function(image=encoding_image(), volumes={"/data": volume}, cpu=16, memory=49152, timeout=3600)
def encode():
    import shutil
    import subprocess
    from contextlib import ExitStack
    from pathlib import Path

    if (base / "train.bin").exists():
        raise FileExistsError("A tokenized training set already exists on this volume")
    if json.loads((base / "source.json").read_text())["counts"] != {"train": 600000, "test": 1024}:
        raise ValueError("Unexpected train/test split")
    local = Path("/root")
    corpus = local / "train.jsonl"
    vocab = local / "mgt.vocab"
    shutil.copyfile(base / "train.jsonl", corpus)
    subprocess.run(["/tools/jaide-vocab-train", corpus, vocab, "16384", "33554432"], check=True)
    for artifact in (vocab, local / "mgt.vocab.anchors"):
        shutil.copyfile(artifact, base / artifact.name)
    with (base / "tokens.hex").open("wb") as target:
        subprocess.run(["/tools/jaide-dialogue", vocab, "tokens"], stdout=target, check=True)

    def convert(path):
        dest = path.with_suffix(".bin")
        with path.open("rb") as source, dest.open("wb") as target:
            subprocess.run(
                ["/tools/jaide-dialogue", vocab, "pairs"], stdin=source, stdout=target, check=True
            )
        print(dest.name, dest.stat().st_size // 16, flush=True)
        return dest

    test = local / "test.jsonl"
    shutil.copyfile(base / test.name, test)
    shutil.copyfile(convert(test), base / "test.bin")
    volume.commit()
    paths = []
    with ExitStack() as stack, corpus.open("rb") as source:
        for i, line in enumerate(source):
            if i % 10000 == 0:
                paths.append(local / f"shard-{len(paths):03}.jsonl")
                target = stack.enter_context(paths[-1].open("wb"))
            target.write(line)
    count = 0
    with (
        concurrent.futures.ThreadPoolExecutor(14) as pool,
        (local / "train.bin").open("wb") as dest,
    ):
        for shard in pool.map(convert, paths):
            with shard.open("rb") as src:
                shutil.copyfileobj(src, dest, 8 << 20)
            shard.unlink()
        count = dest.tell() // 16
    if count < 50000000:
        raise ValueError(count)
    print("Training tokens", count, flush=True)
    with (local / "train.bin").open("rb") as src, (base / "train.bin").open("wb") as dst:
        shutil.copyfileobj(src, dst, 8 << 20)
    volume.commit()


@app.local_entrypoint()
def tokenize():
    encode.remote()
