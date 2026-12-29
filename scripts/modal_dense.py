import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

app = modal.App("jaide-dense-dialogue")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
data = Path("/data/dense-dialogue")
source = Path(__file__).resolve().parents[1] / "src/hw/accel/rsf_dialogue.cu"
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .add_local_file(source, "/code/rsf_dialogue.cu")
)
mounts = {"/data": volume}


def training_env(fp8, compensated, ce_only=False, verify=False):
    env = os.environ.copy()
    for key, enabled in {
        "JAIDE_FP8_ADJOINT": fp8,
        "JAIDE_CE_ONLY": ce_only,
        "JAIDE_BENCH_RELOAD": verify,
        "JAIDE_COMPENSATED": compensated,
    }.items():
        env.pop(key, None)
        if enabled:
            env[key] = "1"
    return env


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(image=image, cpu=4, memory=8192, volumes=mounts, timeout=600)
def build():
    code = Path("/code/rsf_dialogue.cu")
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-arch=sm_100",
            "-Xptxas=-v",
            str(code),
            "-lcublas",
            "-lcublasLt",
            "-o",
            "/root/rsf",
        ],
        check=True,
    )
    name = "rsf-" + digest(code)[:16]
    shutil.copy2("/root/rsf", data / name)
    volume.commit()
    print(name, flush=True)


@app.function(
    image=image,
    gpu="B200:1",
    cpu=6,
    memory=49152,
    volumes=mounts,
    timeout=21600,
    scaledown_window=2,
)
def train(
    name: str, resume: bool, batch_cap: int = 32768, fp8: bool = False,
    billion: bool = False, compensated: bool = False,
):
    if batch_cap not in (8192, 16384, 32768):
        raise ValueError("Invalid batch cap")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid run name")
    folder = data / name
    source_hash = digest("/code/rsf_dialogue.cu")
    config = {
        "sha256": source_hash,
        "run": name,
        "executable": "rsf-" + source_hash[:16],
        "epochs": 1,
        "batch_cap": batch_cap,
        "fp8_adjoint": fp8,
        "billion": billion,
        "compensated": compensated,
    }
    if resume:
        config = json.loads((folder / "config.json").read_text())
        if config["executable"] != "rsf-" + config["sha256"][:16] or not re.fullmatch(
            "[a-f0-9]{64}", config["sha256"]
        ):
            raise ValueError("Invalid saved executable")
    exe = data / config["executable"]
    if not exe.is_file():
        raise FileNotFoundError("Build the CUDA executable before training")
    corpus = data / ("train-1b.bin" if config.get("billion") else "train.bin")
    if config.get("billion") and corpus.stat().st_size != 16 * 1_000_000_000:
        raise ValueError("train-1b.bin must contain exactly 1,000,000,000 MGT records")
    manifest = "source-1b.json" if config.get("billion") else "source.json"
    for item in (corpus.name, "test.bin", "mgt.vocab", "tokens.hex", manifest):
        if (data / item).stat().st_size == 0:
            raise ValueError(f"Empty corpus artifact {item}")
    folder.mkdir(exist_ok=resume)
    ckpt = folder / "dense.ckpt"
    local = Path("/root/dense.ckpt")
    if resume:
        shutil.copyfile(ckpt, local)
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    )
    if len(smi.strip().splitlines()) != 1 or "B200" not in smi:
        raise RuntimeError(smi)
    print(smi, flush=True)
    if not resume:
        config["train_sha256"] = digest(corpus)
        config["train_records"] = corpus.stat().st_size // 16
        config["vocab_sha256"] = digest(data / "mgt.vocab")
        config["test_sha256"] = digest(data / "test.bin")
        config["data_source"] = json.loads((data / manifest).read_text())
        (folder / "config.json").write_text(json.dumps(config, indent=2))
    else:
        for key, filename in (("train_sha256", corpus.name), ("vocab_sha256", "mgt.vocab"), ("test_sha256", "test.bin")):
            if key in config and digest(data / filename) != config[key]:
                raise ValueError(f"Corpus changed since training: {filename}")
    volume.commit()
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw",
            "--format=csv",
            "-l",
            "5",
            "-f",
            str(folder / "gpu.csv"),
        ]
    )
    try:
        with (folder / "train.log").open("a") as log:
            proc = subprocess.Popen(
                [
                    exe,
                    "resume" if resume else "train",
                    str(config["batch_cap"]),
                    local,
                    corpus,
                    data / "test.bin",
                    "3000",
                ],
                env=training_env(config.get("fp8_adjoint", False), config.get("compensated", False)),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in proc.stdout:
                print(line.strip(), flush=True)
                log.write(line)
                log.flush()
                if line.startswith("saved="):
                    temp = folder / "dense.incoming"
                    with local.open("rb") as src, temp.open("wb") as target:
                        shutil.copyfileobj(src, target, 8 << 20)
                    temp.replace(ckpt)
                    (folder / "progress.txt").write_text(line)
                    volume.commit()
            if proc.wait():
                raise RuntimeError(proc.returncode)
    finally:
        monitor.terminate()
        monitor.wait()
        volume.commit()
    subprocess.run([exe, "eval", "8192", ckpt, data / "test.bin", folder / "pred.bin"], check=True)
    volume.commit()


@app.local_entrypoint()
def main(
    name: str = "dense-reversible-01",
    run: bool = False,
    resume: bool = False,
    batch_cap: int = 32768,
    fp8: bool = False,
    billion: bool = False,
    compensated: bool = False,
):
    if run or resume:
        train.remote(name, resume, batch_cap, fp8, billion, compensated)
    else:
        build.remote()


@app.function(
    image=image, gpu="B200:1", cpu=4, memory=49152, volumes=mounts, timeout=900, scaledown_window=2
)
def benchmark(
    steps: int = 32,
    sweep: bool = False,
    verify: bool = False,
    compensated: bool = False,
    fp8: bool = False,
    compare: bool = False,
    ce_only: bool = False,
):
    if not 1 <= steps <= 500:
        raise ValueError("Expected 1 to 500 measured updates")
    exe = data / ("rsf-" + digest("/code/rsf_dialogue.cu")[:16])
    parent = data / "dense-chat-01"
    checkpoint = Path("/root/parent.ckpt")
    shutil.copyfile(parent / "dense.ckpt", checkpoint)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    if len(gpu.splitlines()) != 1 or "B200" not in gpu:
        raise RuntimeError(gpu)
    print(gpu, flush=True)
    if verify:
        subprocess.run(
            [exe, "eval", "8192", parent / "model.bf16", data / "test.bin", "/root/replay"], check=True
        )
        if Path("/root/replay").read_bytes() != (parent / "pred.bin").read_bytes():
            raise ValueError("Inference regression")
        print("All held-out predictions match", flush=True)
    for cap in ([8192, 16384, 32768] if sweep else [16384]):
        for mixed in ([False, True] if compare else [fp8]):
            print("batch_cap", cap, "fp8_adjoint", mixed, flush=True)
            env = training_env(mixed, compensated, ce_only, verify)
            subprocess.run(
                [exe, "bench", str(cap), checkpoint, data / "train.bin", str(steps)],
                env=env,
                check=True,
            )
