import shutil
import subprocess
from pathlib import Path

import modal

app = modal.App("jaide-reversible-test")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi")
data = Path("/data/dense-dialogue")
root = Path(__file__).resolve().parents[1]
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .add_local_file(root / "src/hw/accel/rsf_dialogue.cu", "/code/hw/accel/rsf_dialogue.cu")
    .add_local_file(root / "src/tests/dense_fp8.cuh", "/code/tests/dense_fp8.cuh")
    .add_local_file(root / "src/tests/dense_reversible.cu", "/code/tests/dense_reversible.cu")
)


@app.function(image=image, cpu=4, memory=12288, timeout=600)
def build():
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-arch=sm_100",
            "-O3",
            "/code/tests/dense_reversible.cu",
            "-lcublas",
            "-lcublasLt",
            "-o",
            "/root/check",
        ],
        check=True,
    )
    return Path("/root/check").read_bytes()


@app.function(
    image=image,
    gpu="B200:1",
    cpu=6,
    memory=32768,
    volumes={"/data": volume},
    timeout=600,
    scaledown_window=2,
)
def run(binary: bytes):
    file = Path("/root/check")
    file.write_bytes(binary)
    file.chmod(0o700)
    checkpoint = Path("/root/dense.ckpt")
    shutil.copyfile(data / "dense-01/dense.ckpt", checkpoint)
    with (data / "train.bin").open("rb") as stream:
        records = stream.read(16 * (1 << 20))
    end = len(records)
    while end and records[end - 8 : end - 6] != b"\x03\x00":
        end -= 16
    corpus = Path("/root/records.bin")
    corpus.write_bytes(records[:end])
    subprocess.run([file, checkpoint, corpus], check=True)


@app.local_entrypoint()
def main():
    run.remote(build.remote())
