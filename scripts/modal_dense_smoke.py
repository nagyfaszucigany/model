import subprocess
from pathlib import Path

import modal

app = modal.App("jaide-restore-eval")
vol = modal.Volume.from_name("jaide-1b-fineweb-ssi")
image = modal.Image.from_registry(
    "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11"
).entrypoint([])


@app.function(
    image=image,
    gpu="B200:1",
    volumes={"/data": vol},
    timeout=420,
    scaledown_window=2,
    cpu=4,
    memory=32768,
)
def verify(executable):
    data = Path("/data/dense-dialogue")
    exe = data / executable
    pred = Path("/root/results.bin")
    with (data / "train.bin").open("rb") as f:
        raw = f.read(16 * 1048576)
    n = len(raw)
    while n and raw[n - 8 : n - 6] != b"\x03\x00":
        n -= 16
    corpus = Path("/root/short.bin")
    corpus.write_bytes(raw[:n])
    import struct

    def report(line):
        print(line, end="", flush=True)
        if line.startswith("step=50 "):
            subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv"], check=True
            )

    path = Path("/root/sample.ckpt")
    for binary in [exe, data / "rsf-5c1c2eae3420035b"]:
        print(binary, flush=True)
        args = [binary, "train", "16384", path, corpus, data / "test.bin", "0"]
        if binary == exe:
            with subprocess.Popen(
                args[:-1] + ["50"], stdout=subprocess.PIPE, text=True
            ) as proc:
                for line in proc.stdout:
                    report(line)
                    if line.startswith("saved=50 "):
                        proc.terminate()
                        break
                else:
                    raise RuntimeError("no intermediate checkpoint")
            with path.open("rb") as ck:
                magic, width, layers, vocab, count, step, pos, total = struct.unpack(
                    "<8s4I3Q", ck.read(48)
                )
                offset = 48 + 12 * count
                if (
                    magic != b"JAIDES01"
                    or step != 50
                    or layers != 22
                    or not 0 < pos < total
                    or total != n // 16
                    or path.stat().st_size != offset + 2 * (count - 2 * width * vocab)
                ):
                    raise ValueError("invalid checkpoint")
                ck.seek(offset)
                if not any(ck.read(65536)):
                    raise ValueError("empty cross terms")
            args[1] = "resume"
        with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                report(line)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, args)
        subprocess.run(
            [binary, "eval", "8192", path, data / "test.bin", pred], check=True
        )
        path.unlink()
    for run in ["dense-01", "dense-chat-01"]:
        subprocess.run(
            [exe, "eval", "8192", data / run / "model.bf16", data / "test.bin", pred],
            check=True,
        )
        if pred.read_bytes() != (data / run / "pred.bin").read_bytes():
            raise ValueError(run)
        print(run, "identical", pred.stat().st_size // 4, flush=True)


@app.local_entrypoint()
def main():
    from dense_build import source_id

    verify.remote("rsf-" + source_id()[:16])
