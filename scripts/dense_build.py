import hashlib
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
accel = root / "src/hw/accel"


def source_id():
    digest = hashlib.sha256()
    for path in [
        Path(__file__),
        root / "scripts/modal_dense.py",
        accel / "rsf_dialogue.cu",
        accel / "dense_sfd.cuh",
        accel / "dense_sfd.fut",
        accel / "sfd_common.fut",
        root / "src/dense_tensor.zig",
        root / "src/optimizer/sfd.zig",
        root / "src/core/tensor.zig",
        root / "src/core/types.zig",
        root / "src/core/memory.zig",
    ]:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def compile_bridge():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        subprocess.run(
            ["futhark", "cuda", "--library", "-o", folder / "sfd", accel / "dense_sfd.fut"],
            check=True,
        )
        subprocess.run(
            [
                "zig",
                "build-obj",
                root / "src/dense_tensor.zig",
                "-lc",
                "-OReleaseFast",
                "-target",
                "x86_64-linux-gnu",
                "-mcpu=x86_64_v3",
                "-fcompiler-rt",
                "-fPIC",
                f"-femit-bin={folder}/bridge.o",
            ],
            check=True,
        )
        return tuple((folder / name).read_bytes() for name in ("sfd.c", "sfd.h", "bridge.o"))
