import hashlib
import json
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("jaide-dialogue-adapt")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
data = Path("/data/dense-dialogue")
binaries = Path(os.getenv("JAIDE_BIN_DIR", "zig-out/bin"))
prep = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pyarrow", "requests", "pyahocorasick==2.1.0")
    .add_local_file(binaries / "jaide-dialogue", "/tools/jaide-dialogue")
)
source = Path(__file__).resolve().parents[1] / "src/hw/accel/rsf_dialogue.cu"
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .add_local_file(source, "/code/rsf_dialogue.cu")
)

datasets = {
    "hu": (
        "saillab/alpaca-hungarian-cleaned",
        "0344fef2a2bc80d447a4edfa43cc3f52f15ca8cb",
        "data/train-00000-of-00001-cc52e19370e53778.parquet",
    ),
    "en": (
        "tatsu-lab/alpaca",
        "dce01c9b08f87459cf36a430d809084718273017",
        "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
    ),
    "chat": (
        "HuggingFaceH4/no_robots",
        "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
        "data/train-00000-of-00001.parquet",
    ),
    "short": (
        "google-research-datasets/nq_open",
        "5dd9790a83002ad084ddeb7c420dc716852c6f28",
        "nq_open/train-00000-of-00001.parquet",
    ),
}


@app.function(image=prep, cpu=6, memory=12288, volumes={"/data": volume}, timeout=900)
def prepare(excluded: list[str]):
    import random
    import shutil
    import unicodedata

    import ahocorasick
    import pyarrow.parquet as pq
    import requests

    def norm(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    def key(text):
        return hashlib.sha256(norm(text).encode()).digest()

    def fetch(repo, ref, name):
        response = requests.get(
            f"https://huggingface.co/datasets/{repo}/resolve/{ref}/{name}", timeout=120
        )
        response.raise_for_status()
        path = Path("/root") / name.split("/")[-1]
        path.write_bytes(response.content)
        return pq.read_table(path).to_pylist()

    if (data / "adapt.bin").exists():
        raise FileExistsError("Prepared adaptation data already exist")
    match = ahocorasick.Automaton()
    for q in excluded:
        match.add_word(norm(q), True)
    match.make_automaton()
    seen = set()
    with (data / "test.jsonl").open() as stream:
        test = [json.loads(line) for line in stream]
    answers = {key(row["answer"]) for row in test}
    seen.update(key(row["question"]) for row in test)
    train = Path("/root/train.jsonl")
    shutil.copyfile(data / train.name, train)
    with train.open() as stream:
        for line in stream:
            seen.add(key(json.loads(line)["question"]))
    rng = random.Random(443)
    training = []
    heldout = []
    sizes = {}
    for group, spec in datasets.items():
        pairs = []
        for row in fetch(*spec):
            if group == "short":
                if not row["answer"]:
                    continue
                q = row["question"].rstrip("?") + "?"
                a = row["answer"][0]
            elif group == "chat":
                turns = [m for m in row["messages"] if m["role"] != "system"]
                if len(turns) < 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
                    continue
                q, a = turns[0]["content"], turns[1]["content"]
            else:
                q = row["instruction"] or ""
                extra = (row["input"] or "").strip()
                if extra and extra.casefold() != "nan":
                    q += "\n" + extra
                a = row["output"] or ""
            q, a = q.strip(), a.strip()
            if not (6 <= len(q) <= 480 and 1 <= len(a) <= 700):
                continue
            if key(q) in seen or key(a) in answers or a.casefold() == "nan":
                continue
            if any(match.iter(norm(q))) or any(match.iter(norm(a))):
                continue
            if "<tool" in a or "provided tools" in a or "tool_call" in q:
                continue
            seen.add(key(q))
            pairs.append({"question": q, "answer": a, "group": group})
        rng.shuffle(pairs)
        heldout.extend(pairs[:256])
        selected = pairs[256:25256] if group == "short" else pairs[256:]
        sizes[group] = len(selected)
        training.extend(selected)
        print(group, len(selected), flush=True)
    rng.shuffle(training)
    if len(heldout) != 1024 or len(training) < 60000:
        raise ValueError(sizes)
    meta = {
        "datasets": datasets,
        "train_counts": sizes,
        "test_per_source": 256,
        "excluded_prompts": len(excluded),
    }
    for rows, name in ((heldout, "adapt-test"), (training, "adapt")):
        path = Path("/root") / (name + ".bin")
        with path.open("wb") as target:
            payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            subprocess.run(
                ["/tools/jaide-dialogue", data / "mgt.vocab", "pairs"],
                input=payload,
                stdout=target,
                check=True,
            )
        meta[name + "_positions"] = path.stat().st_size // 16
        with path.open("rb") as f:
            meta[name + "_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        shutil.copyfile(path, data / path.name)
    (data / "adapt-source.json").write_text(json.dumps(meta, indent=2))
    volume.commit()
    print(meta, flush=True)


@app.local_entrypoint()
def main(folder: str = "results"):
    import pyarrow.parquet as pq

    questions = pq.read_table(Path(folder) / "csqa.parquet", columns=["question"])[
        "question"
    ].to_pylist()
    generated = json.loads((Path(folder) / "generations.json").read_text())["generations"]
    prepare.remote(questions + sorted({entry["question"] for entry in generated}))


@app.function(
    image=image,
    gpu="B200:1",
    cpu=6,
    memory=49152,
    volumes={"/data": volume},
    timeout=1800,
    scaledown_window=2,
)
def train():
    import shutil

    sha = hashlib.sha256(Path("/code/rsf_dialogue.cu").read_bytes()).hexdigest()
    exe = data / ("rsf-" + sha[:16])
    parent = data / "dense-01"
    folder = data / "dense-chat-01"
    meta = json.loads((data / "adapt-source.json").read_text())
    if not exe.is_file() or not (parent / "model.bf16").is_file():
        raise FileNotFoundError("Build and evaluate the parent run first")
    folder.mkdir()
    config = {
        "run": folder.name,
        "executable": exe.name,
        "sha256": sha,
        "parent": parent.name,
        "source": meta,
        "epochs": 1,
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    volume.commit()
    checkpoint = Path("/root/chat.ckpt")
    with (folder / "train.log").open("w") as log:

        def execute(*args):
            with subprocess.Popen(
                [exe, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            ) as proc:
                for line in proc.stdout:
                    print(line.rstrip(), flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait():
                    raise RuntimeError(proc.returncode)

        execute(
            "score", "8192", parent / "model.bf16", data / "adapt-test.bin", folder / "before.pred"
        )
        execute(
            "adapt",
            "16384",
            checkpoint,
            data / "adapt.bin",
            data / "adapt-test.bin",
            "0",
            parent / "dense.ckpt",
        )
        execute(
            "score",
            "8192",
            checkpoint,
            data / "adapt-test.bin",
            folder / "after.pred",
            data / "test.bin",
            folder / "pred.bin",
        )
        shutil.copyfile(checkpoint, folder / "dense.incoming")
        (folder / "dense.incoming").replace(folder / "dense.ckpt")
    volume.commit()


@app.local_entrypoint()
def fit():
    train.remote()
