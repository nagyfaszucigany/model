import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

import modal

app = modal.App("jaide-dense-chat")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
data = Path("/data/dense-dialogue")
binaries = Path(os.getenv("JAIDE_BIN_DIR", "zig-out/bin"))
source = Path(__file__).resolve().parents[1] / "src/hw/accel/rsf_dialogue.cu"
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .pip_install("numpy==2.2.6")
    .add_local_file(binaries / "jaide-dialogue", "/tools/jaide-dialogue")
    .add_local_file(source, "/code/rsf_dialogue.cu")
)
prompts = [
    "What is the capital of France?",
    "What is the capital of Hungary?",
    "What is 7 + 5? Answer with the number only.",
    "Which is larger, 18 or 81?",
    "Complete the sequence: 2, 4, 6, 8,",
    "Translate 'good morning' into Spanish.",
    "The key is in the red box. What color is the box containing the key?",
    "The key is in the blue box. What color is the box containing the key?",
    "Reply with exactly the word apple.",
    "In one sentence, explain why plants need sunlight.",
    "Write a polite invitation to a birthday party on Saturday.",
    "Hello! How are you today?",
    "Mi Magyarország fővárosa?",
    "Szia! Miben tudsz segíteni?",
]


@contextmanager
def worker(args):
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield process
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"{args[0]} exited with code {process.returncode}")


def exchange(process, payload, length):
    process.stdin.write(payload)
    process.stdin.flush()
    result = process.stdout.read(length)
    if len(result) != length:
        raise EOFError(f"{process.args[0]} returned {len(result)} of {length} bytes")
    return result


def prefix(tokenizer, question, generated, capacity):
    request = (
        json.dumps({"question": question, "generated": generated}, ensure_ascii=False).encode()
        + b"\n"
    )
    header = exchange(tokenizer, request, 4)
    (count,) = struct.unpack("<I", header)
    if count > capacity or not count:
        raise ValueError(f"Prompt requires {count} positions, capacity {capacity}")
    encoded = tokenizer.stdout.read(count * 16)
    if len(encoded) != count * 16:
        raise EOFError("Incomplete token stream")
    return header + encoded


def logits(server, encoded):
    import numpy as np

    raw = exchange(server, encoded, 16384 * 2)
    scores = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite logits")
    scores[:3] = -np.inf
    return scores


def feedback(scores, generated, context):
    boosts = {}
    for hint in context["hints"]:
        ids = hint["ids"]
        if len(generated) < len(ids) and generated == ids[: len(generated)]:
            nxt = ids[len(generated)]
            weight = (18 if hint["direct"] else 2) * hint["confidence"]
            boosts[nxt] = max(weight, boosts.get(nxt, 0.0))
    recent = generated[-64:]
    active = {}
    for edge in context["links"]:
        src = edge["source"]
        for end in range(len(recent), len(src) - 1, -1):
            if recent[end - len(src) : end] == src:
                active[tuple(src)] = 0.94 ** (len(recent) - end)
                break
    for _ in range(3):
        propagated = {}
        for edge in context["links"]:
            strength = active.get(tuple(edge["source"]), 0.0) * edge["weight"]
            ids = edge["target"]
            if strength <= 0 or tuple(ids) in active:
                continue
            propagated[tuple(ids)] = max(propagated.get(tuple(ids), 0.0), 0.6 * strength)
            for size in range(min(len(ids) - 1, len(recent)), -1, -1):
                if size == 0 or recent[-size:] == ids[:size]:
                    nxt = ids[size]
                    boosts[nxt] = max(boosts.get(nxt, 0.0), 3.0 * strength)
                    break
        if not propagated:
            break
        active.update(propagated)
    for token, bonus in boosts.items():
        if 4 <= token < len(scores):
            scores[token] += bonus


def generate(tokenizer, server, tokens, question, limit, temperature, seed, capacity, context):
    import numpy as np

    rng = np.random.default_rng(seed)
    generated = []
    reason = "length"
    for _ in range(limit):
        encoded = prefix(tokenizer, question, generated, capacity)
        scores = logits(server, encoded)
        feedback(scores, generated, context)
        if temperature == 0:
            nxt = int(scores.argmax())
        else:
            top = np.argsort(-scores, kind="stable")[:40]
            weights = np.exp((scores[top].astype(float) - float(scores[top[0]])) / temperature)
            nxt = int(rng.choice(top, p=weights / weights.sum()))
        if nxt == 3:
            reason = "eos"
            break
        generated.append(nxt)
        direct = [h for h in context["hints"] if h["direct"]]
        if len(direct) == 1 and generated == direct[0]["ids"]:
            reason = "graph_answer"
            break
        if len(encoded) == 4 + 16 * capacity:
            reason = "capacity"
            break
    text = b"".join(tokens[i] for i in generated).decode("utf-8", errors="replace")
    return {
        "question": question,
        "answer": text,
        "ids": generated,
        "stop": reason,
        "temperature": temperature,
        "seed": seed,
    }


def prefix_checks(tokenizer, server, capacity):
    import numpy as np

    records = np.fromfile(data / "test.bin", dtype="<u2").reshape(-1, 8)
    gold = np.fromfile("/root/correct.pred", dtype="<i4")
    questions = [
        json.loads(line)["question"] for line in (data / "test.jsonl").read_text().splitlines()
    ]
    starts = np.flatnonzero(records[:, 5] == 0)
    first = np.flatnonzero(np.diff(records[:, 6].astype(int), prepend=0) == 1)
    checks = []
    for i in range(0, len(starts), 32):
        for offset in (0, 3, 17, 64):
            end = first[i] + offset
            if end >= (starts[i + 1] if i + 1 < len(starts) else len(records)):
                continue
            known = records[first[i] : end, 4].tolist()
            encoded = prefix(tokenizer, questions[i], known, capacity)
            rows = np.frombuffer(encoded[4:], dtype="<u2").reshape(-1, 8)
            if not np.array_equal(rows[:, :4], records[starts[i] : end + 1, :4]):
                raise ValueError(f"Deployment prefix mismatch at dialogue {i} offset {offset}")
            checks.append(int(logits(server, encoded).argmax()) == int(gold[end]))
    return {"prefixes": len(checks), "identical_argmax": sum(checks)}


@app.function(
    image=image,
    gpu="B200:1",
    cpu=4,
    memory=24576,
    volumes={"/data": volume},
    timeout=1200,
    scaledown_window=2,
    max_containers=1,
)
def run(
    name: str, question: str, test: bool, limit: int, temperature: float, seed: int, facts: str
):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid run name")
    if not test and not (0 < len(question.strip()) <= 3000):
        raise ValueError("Provide a nonempty question up to 3000 characters")
    if not (1 <= limit <= 1024 and 0 <= temperature <= 2 and seed >= 0):
        raise ValueError("Invalid decoding options")
    if len(facts.encode()) > 8192 or (test and facts):
        raise ValueError("Facts must fit 8192 bytes and are disabled in benchmark mode")
    folder = data / name
    config = json.loads((folder / "config.json").read_text())
    sha = hashlib.sha256(Path("/code/rsf_dialogue.cu").read_bytes()).hexdigest()
    model = folder / "model.bf16"
    packed = not test and model.is_file()
    exe = data / ("rsf-" + sha[:16] if test or packed else config["executable"])
    if not exe.is_file():
        raise FileNotFoundError("Run the Modal dense build for the current source first")
    ckpt = model if packed else folder / "dense.ckpt"
    with ckpt.open("rb") as f:
        magic, width, layers, vocab, params, step, seen, total = struct.unpack(
            "<8sIIIIQQQ", f.read(48)
        )
    if magic not in ((b"JAIDEB01",) if packed else (b"JAIDED01", b"JAIDED02")) or (
        test and seen != total
    ):
        raise ValueError("Unexpected checkpoint format or incomplete evaluation run")
    report = {
        "run": name,
        "step": step,
        "seen": seen,
        "total": total,
        "params": params,
        "width": width,
        "layers": layers,
        "executable": exe.name,
        "training_executable": config["executable"],
        "generations": [],
    }
    if test:
        local = Path("/root/model.bf16")
        subprocess.run([exe, "export", "1", ckpt, local], check=True)
        ckpt = local
        with local.open("rb") as stream:
            report["bf16_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        report["bf16_bytes"] = local.stat().st_size
        command = [
            exe,
            "score",
            "8192",
            ckpt,
            data / "test.bin",
            "/root/correct.pred",
            data / "benchmark.bin",
            "/root/alternate.pred",
        ]
        report["summary"] = subprocess.check_output(command, text=True)
        print(report["summary"], flush=True)
        original = folder / "pred.bin"
        if original.is_file():
            if original.read_bytes() != Path("/root/correct.pred").read_bytes():
                raise RuntimeError("Export changed original checkpoint predictions")
            report["all_predictions_match"] = True
        temp = folder / "model.incoming"
        shutil.copyfile(ckpt, temp)
        temp.replace(model)
        volume.commit()
    tokens = [bytes.fromhex(line) for line in (data / "tokens.hex").read_text().splitlines()]
    if len(tokens) != vocab:
        raise ValueError("Tokenizer vocabulary mismatch")
    capacity = 4096
    with (
        worker(["/tools/jaide-dialogue", data / "mgt.vocab", "prompt"]) as tokenizer,
        worker(["/tools/jaide-dialogue", data / "mgt.vocab", "knowledge"]) as graph,
        worker([exe, "serve", str(capacity), ckpt]) as server,
    ):
        if test:
            report["consistency"] = prefix_checks(tokenizer, server, capacity)
            print(report["consistency"], flush=True)
        for q in prompts if test else [question]:
            graph.stdin.write(json.dumps({"question": q, "facts": facts}).encode() + b"\n")
            graph.stdin.flush()
            context = json.loads(graph.stdout.readline())
            report.setdefault("feedback", []).append(context)
            for t in (0.0, 0.75) if test else (temperature,):
                result = generate(tokenizer, server, tokens, q, limit, t, seed, capacity, context)
                report["generations"].append(result)
                if test:
                    print(
                        json.dumps(
                            {k: v for k, v in result.items() if k != "ids"}, ensure_ascii=False
                        ),
                        flush=True,
                    )
    if test:
        output = folder / "evaluation"
        output.mkdir(exist_ok=True)
        for filename in (
            "correct.pred",
            "correct.pred.nll",
            "alternate.pred",
            "alternate.pred.nll",
        ):
            shutil.copyfile(Path("/root") / filename, output / filename)
        (output / "generations.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        volume.commit()
    return report


@app.local_entrypoint()
def main(
    name: str = "dense-01",
    question: str = "",
    test: bool = False,
    limit: int = 96,
    temperature: float = 0.75,
    seed: int = 42,
    output: str = "generations.json",
    facts: str = "",
):
    if not question.strip() and not test:
        raise ValueError("Use --question or --test")
    report = run.remote(name, question, test, limit, temperature, seed, facts)
    if test:
        Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        print(report["generations"][0]["answer"])
