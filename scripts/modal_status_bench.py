import contextlib
import csv
import hashlib
import json
import math
import os
import selectors
import shutil
import signal
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "jaide-status-bench"
SOURCE_PROJECT_DIR = Path(__file__).resolve().parents[1]
LOCAL_PROJECT_DIR = SOURCE_PROJECT_DIR if (SOURCE_PROJECT_DIR / "build.zig").is_file() else Path.cwd()
PROJECT_MOUNT_PATH = Path("/workspace/jaide")
DATA_MOUNT_PATH = Path("/data")
CHECKPOINT_MOUNT_PATH = Path("/checkpoints")
REPORT_MOUNT_PATH = Path("/reports")
BUILD_MOUNT_PATH = Path("/build_artifacts")
SOURCE_SUFFIXES = {".zig", ".fut", ".hs"}
SOURCE_FILENAMES = {"futhark.pkg", "futhark_abi_check.c", "jaide.h"}


def _is_build_source(path: Path) -> bool:
    return (
        path.is_relative_to("src")
        and not path.is_relative_to("src/hw/accel/lib")
        and (path.suffix in SOURCE_SUFFIXES or path.name in SOURCE_FILENAMES)
    )


def _ignore_project_path(path: Path) -> bool:
    local = LOCAL_PROJECT_DIR / path
    if local.is_symlink():
        return True
    if path.is_relative_to("src") and not path.is_relative_to("src/hw/accel/lib"):
        return not (_is_build_source(path) or local.is_dir())
    return path.as_posix() not in {"build.zig", "build.zig.zon", "tokenizer.vocab"}


BENCH_OVERRIDES: Dict[str, str] = {}


def _setting(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    BENCH_OVERRIDES[name] = value
    return value


TOKENIZER_SOURCE_PATH = Path(
    _setting("JAIDE_BENCH_TOKENIZER_SOURCE_PATH", "/workspace/jaide/tokenizer.vocab")
)
GPU_SPEC = _setting("JAIDE_BENCH_GPU", "B200:1")


def _gpu_count_from_spec(spec: str) -> int:
    parts = spec.rsplit(":", 1)
    if len(parts) == 1:
        return 1
    try:
        count = int(parts[1])
    except ValueError as exc:
        raise ValueError("A JAIDE_BENCH_GPU értékének pozitív GPU számmal kell végződnie") from exc
    if count <= 0:
        raise ValueError("A JAIDE_BENCH_GPU értékének pozitív GPU számmal kell végződnie")
    return count

ALLOCATED_GPU_COUNT = _gpu_count_from_spec(GPU_SPEC)
TIMEOUT_SEC = int(_setting("JAIDE_BENCH_TIMEOUT", "86400"))
CPU_TIMEOUT_SEC = int(_setting("JAIDE_CPU_TIMEOUT", "14400"))
PRETOKENIZE_TIMEOUT_SEC = int(_setting("JAIDE_BENCH_PRETOKENIZE_TIMEOUT", "7200"))
PRETOKENIZE_STALL_TIMEOUT_SEC = int(_setting("JAIDE_BENCH_PRETOKENIZE_STALL", "300"))
VOCAB_TRAIN_TIMEOUT_SEC = int(_setting("JAIDE_BENCH_VOCAB_TIMEOUT", "1800"))
VOCAB_CORPUS_BYTES = int(_setting("JAIDE_BENCH_VOCAB_CORPUS_BYTES", "10485760"))


VOCAB_ROOT_EVIDENCE = _setting("JAIDE_BENCH_VOCAB_ROOT_EVIDENCE", "auto")
if VOCAB_ROOT_EVIDENCE not in ("auto", "paradigm", "frequency"):
    raise ValueError(
        "A JAIDE_BENCH_VOCAB_ROOT_EVIDENCE csak 'auto', 'paradigm' vagy 'frequency' lehet"
    )
BUILD_TIMEOUT_SEC = int(_setting("JAIDE_BENCH_BUILD_TIMEOUT", "7200"))
CPU_REQUEST = float(_setting("JAIDE_BENCH_CPU_REQUEST", "32.0"))
CPU_LIMIT = float(_setting("JAIDE_BENCH_CPU_LIMIT", "32.0"))
MEMORY_REQUEST_MB = int(_setting("JAIDE_BENCH_MEMORY_REQUEST", "131072"))
MEMORY_LIMIT_MB = int(_setting("JAIDE_BENCH_MEMORY_LIMIT", "131072"))
MODEL_DIM = int(_setting("JAIDE_BENCH_MODEL_DIM", "8192"))
NUM_LAYERS = int(_setting("JAIDE_BENCH_LAYERS", "24"))
BATCH_SIZE = int(_setting("JAIDE_BENCH_BATCH", "32"))
EPOCHS = int(_setting("JAIDE_BENCH_EPOCHS", "1"))
SAMPLE_CAP = int(_setting("JAIDE_BENCH_SAMPLE_CAP", "50000"))
MAX_SEQ_LEN = int(_setting("JAIDE_BENCH_MAX_SEQ_LEN", "256"))
LEARNING_RATE = _setting("JAIDE_BENCH_LR", "0.0003")
REASONING_CYCLES = int(_setting("JAIDE_BENCH_REASONING_CYCLES", "1"))
RELATIONAL_PASS_INTERVAL = int(_setting("JAIDE_BENCH_RELATIONAL_PASS_INTERVAL", "1000"))
JAIDE_RELATIONAL_FAST = _setting("JAIDE_RELATIONAL_FAST", "1")
NUM_GPUS = int(_setting("JAIDE_BENCH_NUM_GPUS", str(ALLOCATED_GPU_COUNT)))
RECONSTRUCTION_ALPHA = _setting("JAIDE_BENCH_RECONSTRUCTION_ALPHA", "0.3")
PHASE_A_STEPS = int(_setting("JAIDE_BENCH_PHASE_A_STEPS", "500"))
PHASE_B_STEPS = int(_setting("JAIDE_BENCH_PHASE_B_STEPS", "2000"))
SHUFFLE_TARGET_CONTROL = _setting("JAIDE_BENCH_SHUFFLE_TARGET_CONTROL", "0")
TARGET_SOURCE_FROZEN = _setting("JAIDE_BENCH_TARGET_SOURCE_FROZEN", "1")
SPECTRAL_DEPTH_COMPENSATION = _setting("JAIDE_BENCH_SPECTRAL_DEPTH_COMPENSATION", "1")
INFERENCE_STARTUP_TIMEOUT_SEC = int(_setting("JAIDE_INFERENCE_STARTUP_TIMEOUT", "600"))
MASTER_ADDR = _setting("JAIDE_BENCH_MASTER_ADDR", "127.0.0.1")
MASTER_PORT = _setting("JAIDE_BENCH_MASTER_PORT", "29500")
NCCL_DEBUG = _setting("JAIDE_BENCH_NCCL_DEBUG", "WARN")
MASTER_IS_LOOPBACK = MASTER_ADDR in {"127.0.0.1", "localhost", "::1"}
NCCL_IB_DISABLE = _setting("JAIDE_BENCH_NCCL_IB_DISABLE", "1" if MASTER_IS_LOOPBACK else "0")
NCCL_SOCKET_IFNAME = _setting("JAIDE_BENCH_NCCL_SOCKET_IFNAME", "lo" if MASTER_IS_LOOPBACK else "^lo,docker")
CUDA_DEVICE_ORDER = _setting("JAIDE_BENCH_CUDA_DEVICE_ORDER", "PCI_BUS_ID")
DATASET_PATH = _setting("JAIDE_BENCH_DATASET_PATH", "/data/dataset/finephrase_bench.jsonl")
TOKEN_DATASET_PATH = _setting("JAIDE_BENCH_TOKEN_DATASET_PATH", str(Path(DATASET_PATH).with_suffix(".bin")))
PRETOKENIZE_WORKERS = int(_setting("JAIDE_BENCH_PRETOKENIZE_WORKERS", "16"))
CHECKPOINT_PATH = _setting("JAIDE_BENCH_CHECKPOINT_PATH", "/checkpoints/tokenizer.vocab")
VOCAB_SIZE = int(_setting("JAIDE_BENCH_VOCAB_SIZE", "32000"))
SPECTRAL_NORM_TARGET = _setting("JAIDE_BENCH_SPECTRAL_NORM_TARGET", "0.9")
SPECTRAL_POWER_ITERATIONS = int(_setting("JAIDE_BENCH_SPECTRAL_POWER_ITERATIONS", "10"))
SEED_OFFSET = int(_setting("JAIDE_BENCH_SEED_OFFSET", "0"))
GRAD_MEAN = _setting("JAIDE_BENCH_GRAD_MEAN", "true")
NORMALIZED_GRADIENT_FLOW = _setting("JAIDE_BENCH_NORMALIZED_GRADIENT_FLOW", "true")
GRADIENT_CLIP_NORM = _setting("JAIDE_BENCH_GRADIENT_CLIP_NORM", "1.0")
SFD_TRUST_RATIO = _setting("JAIDE_BENCH_SFD_TRUST_RATIO", "0.1")
SFD_WEIGHT_FLOOR = _setting("JAIDE_BENCH_SFD_WEIGHT_FLOOR", "0.001")
SPECTRAL_INTERVAL = int(_setting("JAIDE_BENCH_SPECTRAL_INTERVAL", "100"))
LOGDET_WEIGHT = _setting("JAIDE_BENCH_LOGDET_WEIGHT", "0.001")
VOLUME_WEIGHT = _setting("JAIDE_BENCH_VOLUME_WEIGHT", "")
PREDICTION_WEIGHT = _setting("JAIDE_BENCH_PREDICTION_WEIGHT", "1.0")
RECONSTRUCTION_WEIGHT = _setting("JAIDE_BENCH_RECONSTRUCTION_WEIGHT", "1.0")
PHASE_A_PREDICTION_WEIGHT = _setting("JAIDE_BENCH_PHASE_A_PREDICTION_WEIGHT", "0.0")
RECONSTRUCTION_NOISE = _setting("JAIDE_BENCH_RECONSTRUCTION_NOISE", "0.02")
ANGULAR_WEIGHT = _setting("JAIDE_BENCH_ANGULAR_WEIGHT", "0.1")
ANGULAR_MARGIN = _setting("JAIDE_BENCH_ANGULAR_MARGIN", "0.2")
NORM_STABILITY_WEIGHT = _setting("JAIDE_BENCH_NORM_STABILITY_WEIGHT", "1.0")
RSF_SPECTRAL_INTERVAL = int(_setting("JAIDE_BENCH_RSF_SPECTRAL_INTERVAL", "100"))
EMBEDDING_SPECTRAL_TARGET = _setting("JAIDE_BENCH_EMBEDDING_SPECTRAL_TARGET", "0.9")
EMBEDDING_RMS_TARGET = _setting("JAIDE_BENCH_EMBEDDING_RMS_TARGET", "0.0")
CLIP_MIN = _setting("JAIDE_BENCH_CLIP_MIN", "-5.0")
CLIP_MAX = _setting("JAIDE_BENCH_CLIP_MAX", "5.0")
CHECKPOINT_VERSION = int(_setting("JAIDE_BENCH_CHECKPOINT_VERSION", "7"))
CHECKPOINT_INTERVAL_EPOCHS = int(_setting("JAIDE_BENCH_CHECKPOINT_INTERVAL_EPOCHS", "5"))
RESUME_CHECKPOINT = _setting("JAIDE_BENCH_RESUME_CHECKPOINT", "")
NCU_ENABLE = _setting("JAIDE_BENCH_NCU", "0") == "1"
FORCE_REBUILD = _setting("JAIDE_BENCH_FORCE_REBUILD", "1") == "1"
SKIP_PREP = _setting("JAIDE_BENCH_SKIP_PREP", "0") == "1"
RUN_MODE = _setting("JAIDE_BENCH_RUN_MODE", "all").strip().lower()
INIT_DEADLINE_SEC = int(_setting("JAIDE_BENCH_INIT_DEADLINE", "1800"))
IDLE_WATCHDOG_SEC = int(_setting("JAIDE_BENCH_IDLE_WATCHDOG", "900"))
SKIP_KNOWLEDGE_GRAPH = _setting("JAIDE_BENCH_SKIP_KNOWLEDGE_GRAPH", "1")
GRAPH_CHUNK_SIZE = _setting("JAIDE_BENCH_GRAPH_CHUNK_SIZE", "4096")
INIT_SPECTRAL_ITERS = _setting("JAIDE_BENCH_INIT_SPECTRAL_ITERS", "0")

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name("jaide-bench-data", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("jaide-bench-checkpoints", create_if_missing=True)
report_volume = modal.Volume.from_name("jaide-bench-reports", create_if_missing=True)
build_volume = modal.Volume.from_name("jaide-bench-build", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04",
        add_python="3.11",
    )
    .entrypoint([])
    .run_commands(
        "DEBIAN_FRONTEND=noninteractive apt-get update",
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-change-held-packages "
        "git curl xz-utils build-essential wget ca-certificates pkg-config "
        "libnccl2 libnccl-dev opencl-headers ocl-icd-opencl-dev jq",
        "rm -rf /var/lib/apt/lists/*",
    )
    .run_commands(
        "mkdir -p /opt",
        "curl -fsSL https://ziglang.org/download/0.14.1/zig-x86_64-linux-0.14.1.tar.xz "
        "-o /tmp/zig.tar.xz",
        "echo '24aeeec8af16c381934a6cd7d95c807a8cb2cf7df9fa40d359aa884195c4716c  /tmp/zig.tar.xz' | sha256sum -c -",
        "tar -xJf /tmp/zig.tar.xz -C /opt",
        "rm /tmp/zig.tar.xz",
        "ln -sf /opt/zig-x86_64-linux-0.14.1/zig /usr/local/bin/zig",
        "zig version",
    )
    .run_commands(
        "curl -fsSL https://github.com/diku-dk/futhark/releases/download/v0.26.4/"
        "futhark-0.26.4-linux-x86_64.tar.xz -o /tmp/futhark.tar.xz",
        "echo 'bd07eba4c8f2b39ed7b494bf880a3fc5fe46254cd0cabd8ca1a63e5cf240f300  /tmp/futhark.tar.xz' | sha256sum -c -",
        "mkdir -p /opt/futhark",
        "tar -xJf /tmp/futhark.tar.xz -C /opt/futhark --strip-components=1",
        "ln -sf /opt/futhark/bin/futhark /usr/local/bin/futhark",
        "rm /tmp/futhark.tar.xz",
        "futhark --version | grep -F '0.26.4' || "
        "{ echo 'HIBA: futhark verzió eltérés a telepítés után'; exit 1; }",
    )
    .env(
        {
            "PATH": "/opt/zig-x86_64-linux-0.14.1:/opt/futhark/bin:"
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib",
            **BENCH_OVERRIDES,
        }
    )
    .add_local_dir(
        str(LOCAL_PROJECT_DIR),
        remote_path=str(PROJECT_MOUNT_PATH),
        ignore=_ignore_project_path,
    )
)


def _log(msg: str) -> None:
    print(f"[bench] {msg}", flush=True)


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except FileNotFoundError:
        return


def _source_fingerprint(root: Path = LOCAL_PROJECT_DIR) -> str:
    digest = hashlib.sha256()
    digest.update(b"zig-0.14.1;futhark-0.26.4;cuda-12.8.1;ReleaseSafe\n")
    sources = [root / "build.zig", root / "build.zig.zon"]
    sources.extend(
        path for path in (root / "src").rglob("*")
        if path.is_file() and _is_build_source(path.relative_to(root))
    )
    for path in sorted(sources):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _fingerprint_sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".fingerprint")


def _write_fingerprint(path: Path, fingerprint: str) -> None:
    sidecar = _fingerprint_sidecar(path)
    _write_bytes_atomic(sidecar, (fingerprint + "\n").encode("utf-8"))


def _fingerprint_matches(path: Path, fingerprint: str) -> bool:
    sidecar = _fingerprint_sidecar(path)
    if not path.is_file() or path.stat().st_size == 0 or not sidecar.is_file():
        return False
    try:
        stored = sidecar.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return stored == fingerprint


def _find_latest_binary(name: str, fingerprint: Optional[str] = None) -> Optional[Path]:
    if not BUILD_MOUNT_PATH.exists():
        return None
    candidates = []
    for path in BUILD_MOUNT_PATH.rglob(name):
        try:
            if path.is_file() and path.stat().st_size > 0:
                if fingerprint is not None and not _fingerprint_matches(path, fingerprint):
                    continue
                candidates.append((path.stat().st_mtime_ns, path.as_posix(), path))
        except OSError:
            continue
    newest = max(candidates, default=None)
    return newest[-1] if newest is not None else None


def _classify_training_failure(output: str, timed_out: bool, init_seen: bool) -> str:
    lowered = output.lower()
    if "vocabularyfull" in lowered:
        return "vocabulary_full"
    if "memory_admission_rejected" in lowered:
        return "admission_rejected"
    if "device_memory_query_failed" in lowered:
        return "device_query_failed"
    if "out of memory" in lowered or "cudaerror 2" in lowered or "memoryallocation" in lowered:
        return "oom"
    if "using managed memory" in lowered and not init_seen:
        return "unified_memory_stall"
    if timed_out and not init_seen:
        return "init_stall"
    if timed_out:
        return "idle_stall"
    return "unknown"


def _clear_rank_coordination_files(nccl_id_path: str) -> None:
    base = Path(nccl_id_path)
    _safe_unlink(base)
    _safe_unlink(Path(str(base) + ".ready"))
    try:
        for marker in base.parent.glob(base.name + ".*"):
            if marker.is_file() or marker.is_symlink():
                _safe_unlink(marker)
    except FileNotFoundError:
        pass


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.poll()
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def _run(
    cmd: List[str],
    cwd: str,
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
    timeout: int = 900,
) -> Tuple[int, str, float]:
    if timeout <= 0:
        raise ValueError("Az időkorlátnak pozitívnak kell lennie")
    if not cmd:
        raise ValueError("A parancs nem lehet üres")
    _log(f">>> {' '.join(cmd)}  (munkakönyvtár={cwd})")
    t0 = time.monotonic()
    deadline = t0 + timeout
    output = bytearray()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        bufsize=0,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        with proc.stdout, selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while selector.get_map() or proc.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout, output=bytes(output))
                for key, _ in selector.select(timeout=min(1.0, remaining)):
                    chunk = os.read(key.fd, 65536)
                    if chunk:
                        output.extend(chunk)
                        print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
                    else:
                        selector.unregister(key.fileobj)
    except BaseException:
        _terminate_process_group(proc)
        raise
    dt = time.monotonic() - t0
    rc = proc.wait()
    _log(f"<<< kilépési kód={rc}  időtartam={dt:.2f}s")
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=bytes(output))
    return rc, output.decode("utf-8", errors="replace"), dt


def _run_multirank(
    cmd: List[str],
    cwd: str,
    base_env: Dict[str, str],
    num_gpus: int,
    nccl_id_path: str,
    timeout: int,
    init_deadline_sec: Optional[int] = None,
    idle_watchdog_sec: Optional[int] = None,
    init_marker: str = "[Step ",
) -> Tuple[int, str, float]:
    if num_gpus <= 0:
        raise ValueError("A GPU-k számának legalább 1-nek kell lennie")
    if timeout <= 0:
        raise ValueError("Az időkorlátnak pozitívnak kell lennie")
    if not cmd:
        raise ValueError("A parancs nem lehet üres")

    _log(f">>> több-GPU futtatás {' '.join(cmd)} GPU-szám={num_gpus} (munkakönyvtár={cwd})")
    t0 = last_output = time.monotonic()
    _clear_rank_coordination_files(nccl_id_path)
    procs: List[subprocess.Popen[Any]] = []
    rank_buffers = [bytearray() for _ in range(num_gpus)]
    output_chunks: List[str] = []
    init_seen = False
    stall_reason = None
    failed_rank = None

    def emit(rank: int, data: bytes) -> None:
        nonlocal init_seen
        decoded = data.decode("utf-8", errors="replace")
        init_seen = init_seen or init_marker in decoded
        line = f"[GPU-{rank}] {decoded}"
        output_chunks.append(line)
        print(line, end="", flush=True)

    try:
        with selectors.DefaultSelector() as selector:
            for rank in range(num_gpus):
                rank_env = dict(
                    base_env,
                    WORLD_SIZE=str(num_gpus),
                    RANK=str(rank),
                    LOCAL_RANK=str(rank),
                    JAIDE_NCCL_ID_PATH=nccl_id_path,
                )
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    env=rank_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    bufsize=0,
                    start_new_session=True,
                )
                procs.append(proc)
                assert proc.stdout is not None
                selector.register(proc.stdout, selectors.EVENT_READ, rank)

            while selector.get_map() or any(proc.poll() is None for proc in procs):
                now = time.monotonic()
                deadlines = {"global_timeout": t0 + timeout}
                if not init_seen and init_deadline_sec is not None:
                    deadlines["init_deadline"] = t0 + init_deadline_sec
                if idle_watchdog_sec is not None:
                    deadlines["idle_watchdog"] = last_output + idle_watchdog_sec
                watchdog = min(deadlines, key=deadlines.__getitem__)
                remaining = deadlines[watchdog] - now
                if remaining <= 0:
                    stall_reason = watchdog
                    break
                for key, _ in selector.select(timeout=min(1.0, remaining)):
                    rank = key.data
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        if rank_buffers[rank]:
                            emit(rank, bytes(rank_buffers[rank]) + b"\n")
                            rank_buffers[rank].clear()
                        continue
                    last_output = time.monotonic()
                    rank_buffers[rank].extend(chunk)
                    lines = rank_buffers[rank].split(b"\n")
                    rank_buffers[rank] = lines.pop()
                    for line in lines:
                        emit(rank, line + b"\n")
                open_ranks = {key.data for key in selector.get_map().values()}
                failed_rank = next(
                    (rank for rank, proc in enumerate(procs)
                     if proc.poll() not in (0, None) and rank not in open_ranks),
                    None,
                )
                if failed_rank is not None:
                    break
    finally:
        try:
            for rank, proc in enumerate(procs):
                if stall_reason or failed_rank is not None or proc.poll() is None:
                    _terminate_process_group(proc)
                if proc.stdout is not None:
                    proc.stdout.close()
                if rank_buffers[rank]:
                    emit(rank, bytes(rank_buffers[rank]) + b"\n")
        finally:
            _clear_rank_coordination_files(nccl_id_path)

    dt = time.monotonic() - t0
    combined_out = "".join(output_chunks)
    returncodes = [proc.returncode for proc in procs]
    combined_rc = next((code for code in returncodes if code), 0)
    if failed_rank is not None:
        combined_rc = procs[failed_rank].returncode
    classification = _classify_training_failure(combined_out, stall_reason is not None, init_seen)
    _log(f"<<< több-GPU futtatás GPU-szám={num_gpus} kódok={returncodes} időtartam={dt:.2f}s class={classification} init_seen={init_seen} stall={stall_reason}")
    if stall_reason is not None:
        raise RuntimeError(
            f"training_watchdog class={classification} stall={stall_reason} init_seen={init_seen}\n{combined_out}"
        )
    return combined_rc, combined_out, dt


def _write_report(report_dir: Path, name: str, content: str) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    fp = report_dir / name
    with open(fp, "w", encoding="utf-8") as f:
        f.write(content)
    _log(f"Jelentés elmentve: {fp}")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _corpus_fingerprint(path: Path, limit: int) -> Tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as source:
        for line in source:
            if not line.strip(b" \t\n\r"):
                continue
            digest.update(line)
            count += 1
            if count == limit:
                break
    return digest.hexdigest(), count


def _dataset_signature(source_fp: str) -> Dict[str, Any]:
    corpus_digest, sample_count = _corpus_fingerprint(Path(DATASET_PATH), SAMPLE_CAP)
    return {
        "source_fingerprint": source_fp,
        "corpus_sha256": corpus_digest,
        "vocabulary_sha256": _file_sha256(Path(CHECKPOINT_PATH)),
        "sample_count": sample_count,
        "sample_cap": SAMPLE_CAP,
        "maximum_sequence_length": MAX_SEQ_LEN,
        "vocabulary_size": VOCAB_SIZE,
    }


def _dataset_manifest_path(path: Path) -> Path:
    return path.with_name(path.name + ".manifest.json")


def _verified_dataset(path: Path, signature: Dict[str, Any]) -> Optional[Dict[str, int]]:
    meta = _read_token_dataset_meta(path)
    if meta is None:
        return None
    if (
        meta["total_tokens"] != signature["sample_count"] * (MAX_SEQ_LEN + 1)
        or meta["vocabulary_size"] != VOCAB_SIZE
        or meta["maximum_sequence_length"] != MAX_SEQ_LEN
    ):
        return None
    try:
        manifest = json.loads(_dataset_manifest_path(path).read_text(encoding="utf-8"))
        if manifest == dict(signature, dataset_sha256=_file_sha256(path)):
            return meta
    except (OSError, ValueError):
        pass
    return None


def _read_token_dataset_meta(path: Path) -> Optional[Dict[str, int]]:
    try:
        with path.open("rb") as source:
            header = source.read(64)
        if len(header) != 64 or header[:8] != b"JAIDETOK":
            return None
        version, token_type = struct.unpack_from("<II", header, 8)
        header_size, total_tokens, vocabulary_size, maximum_sequence_length = struct.unpack_from(
            "<QQQQ", header, 16
        )
        if version != 1 or token_type != 0 or header_size < 64 or header_size % 64 != 0:
            return None
        if total_tokens <= 0 or vocabulary_size <= 0 or maximum_sequence_length <= 0:
            return None
        expected_size = header_size + total_tokens * 4
        if path.stat().st_size != expected_size:
            return None
        return {
            "header_size": header_size,
            "total_tokens": total_tokens,
            "vocabulary_size": vocabulary_size,
            "maximum_sequence_length": maximum_sequence_length,
        }
    except (OSError, struct.error, ValueError):
        return None


def _tail_new_log_bytes(log_path: Path, offset: int, prefix: str) -> Tuple[int, bool]:
    try:
        size = log_path.stat().st_size
    except OSError:
        return offset, False
    if size <= offset:
        return offset, False
    progressed = True
    with log_path.open("rb") as handle:
        handle.seek(offset)
        chunk = handle.read(min(size - offset, 1024 * 1024))
        new_offset = offset + len(chunk)
    if chunk:
        for line in chunk.decode("utf-8", errors="replace").splitlines():
            print(f"{prefix} {line}", flush=True)
    return new_offset, progressed


def _merge_pretokenized_parts(
    part_outputs: List[Path],
    part_counts: List[int],
    output_tmp: Path,
    max_seq_len: int,
) -> Tuple[int, int]:
    part_meta: List[Dict[str, int]] = []
    total_tokens = 0
    vocabulary_size = 0
    maximum_sequence_length = 0

    for index, count in enumerate(part_counts):
        if count == 0:
            continue
        meta = _read_token_dataset_meta(part_outputs[index])
        if meta is None:
            raise RuntimeError(f"Hibás worker output: {part_outputs[index]}")
        expected_tokens = count * (max_seq_len + 1)
        if meta["total_tokens"] != expected_tokens or meta["maximum_sequence_length"] != max_seq_len:
            raise RuntimeError(
                f"A worker output mérete hibás: {part_outputs[index]} "
                f"(várt tokenek: {expected_tokens}, kapott: {meta['total_tokens']})"
            )
        if vocabulary_size == 0:
            vocabulary_size = meta["vocabulary_size"]
            maximum_sequence_length = meta["maximum_sequence_length"]
        elif (
            vocabulary_size != meta["vocabulary_size"]
            or maximum_sequence_length != meta["maximum_sequence_length"]
        ):
            raise RuntimeError("A worker outputok fejlécei nem egyeznek")
        total_tokens += meta["total_tokens"]
        part_meta.append(meta)

    if not part_meta:
        raise RuntimeError("Egyetlen előtokenizáló worker sem készített kimenetet")

    with output_tmp.open("wb") as target:
        target.write(
            struct.pack(
                "<8sIIQQQQQQ",
                b"JAIDETOK",
                1,
                0,
                64,
                total_tokens,
                vocabulary_size,
                maximum_sequence_length,
                0,
                0,
            )
        )
        for index, count in enumerate(part_counts):
            if count == 0:
                continue
            with part_outputs[index].open("rb") as source:
                source.seek(part_meta.pop(0)["header_size"])
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        target.flush()
        os.fsync(target.fileno())

    return total_tokens, vocabulary_size


def _split_pretokenize_input(
    input_path: Path,
    part_inputs: List[Path],
    samples_per_worker: int,
    sample_cap: int,
) -> List[int]:
    part_counts = [0] * len(part_inputs)
    written = 0
    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(path.open("wb")) for path in part_inputs]
        with input_path.open("rb") as source:
            for raw_line in source:
                if not raw_line.strip(b" \t\n\r"):
                    continue
                if written >= sample_cap:
                    break
                part_index = min(written // samples_per_worker, len(part_inputs) - 1)
                handles[part_index].write(raw_line)
                part_counts[part_index] += 1
                written += 1
    if written == 0:
        raise RuntimeError("A bemeneti dataset nem tartalmaz nem üres rekordot")
    if written != sample_cap:
        raise RuntimeError(
            f"A bemeneti dataset csak {written} nem üres mintát tartalmaz, "
            f"de {sample_cap} szükséges"
        )
    return part_counts


def _worker_logs(work_dir: Path, worker_count: int) -> str:
    chunks: List[str] = []
    for index in range(worker_count):
        log_path = work_dir / f"worker-{index:03d}.log"
        if log_path.is_file():
            content = log_path.read_text(encoding="utf-8", errors="replace")
            if content.strip():
                chunks.append(f"--- worker-{index:03d} ---\n{content}")
    return "\n".join(chunks) if chunks else "(a workerek nem írtak naplót)"


def _parallel_pretokenize(
    pretokenize_bin: Path,
    input_path: Path,
    output_tmp: Path,
    vocab_path: Path,
    max_seq_len: int,
    sample_cap: int,
    project_dir: str,
    env: Dict[str, str],
    timeout: int,
    stall_timeout: int,
) -> Tuple[int, int, float]:
    if sample_cap <= 0:
        raise ValueError("A minta-korlátnak pozitívnak kell lennie")
    if timeout <= 0:
        raise ValueError("Az időkorlátnak pozitívnak kell lennie")
    if stall_timeout <= 0:
        raise ValueError("A megakadás-figyelő időkorlátnak pozitívnak kell lennie")

    worker_count = min(PRETOKENIZE_WORKERS, os.cpu_count() or 1, sample_cap)
    samples_per_worker = (sample_cap + worker_count - 1) // worker_count
    work_dir = Path(tempfile.mkdtemp(prefix="jaide-pretokenize-"))
    part_inputs = [work_dir / f"input-{index:03d}.jsonl" for index in range(worker_count)]
    part_outputs = [work_dir / f"output-{index:03d}.bin" for index in range(worker_count)]
    log_paths = [work_dir / f"worker-{index:03d}.log" for index in range(worker_count)]
    processes: List[Optional[subprocess.Popen[Any]]] = [None] * worker_count
    log_handles: List[Any] = []
    log_offsets = [0] * worker_count
    part_counts = [0] * worker_count
    started_at = time.time()

    try:
        _log(f"Előtokenizálás: {sample_cap} minta {worker_count} workerrel ({samples_per_worker} minta/worker)")
        part_counts = _split_pretokenize_input(input_path, part_inputs, samples_per_worker, sample_cap)
        _log(f"Előtokenizálás bemenet felosztva {time.time() - started_at:.1f}s alatt")

        for index, count in enumerate(part_counts):
            if count == 0:
                continue
            log_handle = log_paths[index].open("w", encoding="utf-8")
            log_handles.append(log_handle)
            processes[index] = subprocess.Popen(
                [
                    str(pretokenize_bin),
                    str(part_inputs[index]),
                    str(part_outputs[index]),
                    str(vocab_path),
                    str(max_seq_len),
                    str(count),
                ],
                cwd=project_dir,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

        deadline = time.monotonic() + timeout
        last_progress = [time.monotonic()] * worker_count
        last_heartbeat = 0.0

        while True:
            running = {
                index: process for index, process in enumerate(processes)
                if process is not None and process.poll() is None
            }
            failures = [
                (index, process.returncode)
                for index, process in enumerate(processes)
                if process is not None and process.returncode not in (0, None)
            ]
            if failures:
                raise RuntimeError(
                    f"Előtokenizálási hiba: {failures}\n{_worker_logs(work_dir, worker_count)}"
                )
            if not running:
                break

            now = time.monotonic()
            for index in range(worker_count):
                if processes[index] is None:
                    continue
                new_offset, worker_progressed = _tail_new_log_bytes(
                    log_paths[index],
                    log_offsets[index],
                    f"[pretokenize-{index:03d}]",
                )
                log_offsets[index] = new_offset
                if worker_progressed:
                    last_progress[index] = now

            if now >= deadline:
                for process in running.values():
                    _terminate_process_group(process)
                raise RuntimeError(
                    "Az előtokenizálás túllépte a teljes időkorlátot "
                    f"({timeout}s), a workerek leállítva\n{_worker_logs(work_dir, worker_count)}"
                )

            stalled = [index for index in running if now - last_progress[index] >= stall_timeout]
            if stalled:
                for process in running.values():
                    _terminate_process_group(process)
                raise RuntimeError(
                    f"Az előtokenizálás megakadt: {stalled} worker {stall_timeout}s óta nem írt kimenetet\n"
                    f"{_worker_logs(work_dir, worker_count)}"
                )

            if now - last_heartbeat >= 15.0:
                last_heartbeat = now
                alive = len(running)
                sizes = sum(
                    part_outputs[index].stat().st_size
                    for index in range(worker_count)
                    if part_outputs[index].is_file()
                )
                _log(
                    f"Előtokenizálás fut: {alive}/{worker_count} worker aktív, "
                    f"kimenet={sizes} bájt, eltelt={now - (deadline - timeout):.1f}s"
                )

            time.sleep(0.5)

        for index in range(worker_count):
            new_offset, _ = _tail_new_log_bytes(
                log_paths[index],
                log_offsets[index],
                f"[pretokenize-{index:03d}]",
            )
            log_offsets[index] = new_offset

        total_tokens, vocabulary_size = _merge_pretokenized_parts(
            part_outputs,
            part_counts,
            output_tmp,
            max_seq_len,
        )

        elapsed = time.time() - started_at
        _log(
            f"Előtokenizálás kész: {sample_cap} minta, {total_tokens} token, "
            f"szótár={vocabulary_size}, {elapsed:.1f}s "
            f"({total_tokens / max(elapsed, 1e-9):.0f} token/s)"
        )
        return sample_cap, output_tmp.stat().st_size, elapsed
    finally:
        for process in processes:
            if process is not None and process.poll() is None:
                _terminate_process_group(process)
        for log_handle in log_handles:
            try:
                log_handle.close()
            except OSError:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)


def _read_vocab(path: Path, legacy: bool = False) -> Tuple[int, bytes]:
    data = path.read_bytes()
    offset = 0

    def unpack(fmt: str) -> tuple:
        nonlocal offset
        values = struct.unpack_from(fmt, data, offset)
        offset += struct.calcsize(fmt)
        return values

    def string() -> bytes:
        nonlocal offset
        (size,) = unpack("<I")
        end = offset + size
        if end > len(data):
            raise ValueError("A szótárban lévő token csonka")
        value = data[offset:end]
        offset = end
        return value

    (count,) = unpack("<I")
    if count == 0 or count > (len(data) - offset) // 8:
        raise ValueError("A szótár tokenjeinek száma érvénytelen")
    tokens: Dict[bytes, int] = {}
    ids = set()
    for _ in range(count):
        token = string()
        (token_id,) = unpack("<I")
        if token in tokens or token_id in ids or token_id >= count:
            raise ValueError("A szótár token-azonosítója érvénytelen")
        tokens[token] = token_id
        ids.add(token_id)

    (bpe_count,) = unpack("<I")
    merge_start = offset
    pair_keys = set()
    converted = bytearray() if legacy else None
    for _ in range(bpe_count):
        if legacy:
            key = string()
            token_id, priority = unpack("<II")
            candidates = []
            for split in range(1, len(key)):
                left = tokens.get(key[:split])
                right = tokens.get(key[split:])
                if left is not None and right is not None and left < token_id and right < token_id:
                    candidates.append((left, right))
            if len(candidates) != 1 or tokens.get(key) != token_id:
                raise ValueError("A régi szótár BPE párja nem állítható vissza egyértelműen")
            left, right = candidates[0]
            assert converted is not None
            converted.extend(struct.pack("<IIII", right, left, token_id, priority))
        else:
            right, left, token_id, _ = unpack("<IIII")
        if left >= count or right >= count or token_id >= count or (left, right) in pair_keys:
            raise ValueError("A szótár BPE párja érvénytelen")
        pair_keys.add((left, right))

    merge_end = offset
    for id_format in ("<I", "<I", "<I", "<Q"):
        (map_count,) = unpack("<I")
        keys = set()
        for _ in range(map_count):
            key = string()
            (token_id,) = unpack(id_format)
            if tokens.get(key) != token_id or key in keys:
                raise ValueError("A szótár morfológiai rekordja érvénytelen")
            keys.add(key)
    if offset != len(data):
        raise ValueError("A szótár váratlan záró adatot tartalmaz")

    if converted is not None:
        return count, data[:merge_start] + converted + data[merge_end:]
    return count, data


def _reformat_legacy_vocab(path: Path) -> bool:
    try:
        _, output = _read_vocab(path, legacy=True)
    except (OSError, ValueError, struct.error):
        return False
    _write_bytes_atomic(path, output)
    return True


def _vocabulary_token_count(path: Path) -> Optional[int]:
    try:
        count, _ = _read_vocab(path)
        return count
    except (OSError, ValueError, struct.error):
        return None


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as target:
        temp_path = Path(target.name)
        try:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
            target.close()
            os.replace(temp_path, path)
        finally:
            _safe_unlink(temp_path)


def _ensure_vocab_binary(project_dir: str, env: Dict[str, str]) -> Path:
    binary = Path(project_dir) / "zig-out" / "bin" / "jaide-vocab-train"
    if binary.is_file():
        return binary
    _log("A szótárépítő bináris hiányzik, fordítása: zig build vocab-train")
    _run(
        ["zig", "build", "vocab-train", "-Doptimize=ReleaseSafe", "-Dskip-futhark=true"],
        cwd=project_dir,
        env=env,
        timeout=CPU_TIMEOUT_SEC,
    )
    if not binary.is_file():
        raise RuntimeError(f"A szótárépítő bináris hiányzik: {binary}")
    return binary


def _prepare_vocabulary(
    dataset_path: Path,
    project_dir: str,
    env: Dict[str, str],
) -> Dict[str, Any]:
    checkpoint_path = Path(CHECKPOINT_PATH)

    existing = _vocabulary_token_count(checkpoint_path)
    if existing is not None:
        return {
            "source_path": str(checkpoint_path),
            "destination_path": str(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "token_count": existing,
            "reused": True,
            "format": "numeric_pair_keys",
            "origin": "checkpoint_volume",
        }

    if checkpoint_path.is_file():
        if _reformat_legacy_vocab(checkpoint_path):
            converted = _vocabulary_token_count(checkpoint_path)
            if converted is not None:
                return {
                    "source_path": str(checkpoint_path),
                    "destination_path": str(checkpoint_path),
                    "bytes": checkpoint_path.stat().st_size,
                    "token_count": converted,
                    "reused": True,
                    "reformatted": True,
                    "format": "numeric_pair_keys",
                    "origin": "checkpoint_volume",
                }
        raise RuntimeError(
            f"A meglévő szótár érvénytelen: {checkpoint_path}. "
            "Új szótár készítéséhez válassz másik JAIDE_BENCH_CHECKPOINT_PATH útvonalat."
        )

    source_path = TOKENIZER_SOURCE_PATH
    if source_path.is_file() and source_path.stat().st_size > 0:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint_path.parent, prefix=".vocabulary-") as work_dir:
            temporary_destination = Path(work_dir) / checkpoint_path.name
            shutil.copyfile(source_path, temporary_destination)
            imported = _vocabulary_token_count(temporary_destination)
            reformatted = imported is None and _reformat_legacy_vocab(temporary_destination)
            if reformatted:
                imported = _vocabulary_token_count(temporary_destination)
            if imported != VOCAB_SIZE:
                raise RuntimeError(
                    f"A projekt szótára nem érvényes {VOCAB_SIZE} tokenes szótár: {source_path}"
                )
            os.replace(temporary_destination, checkpoint_path)
        _safe_unlink(_anchor_list_path(checkpoint_path))
        return {
            "source_path": str(source_path),
            "destination_path": str(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "token_count": imported,
            "reused": False,
            "reformatted": reformatted,
            "format": "numeric_pair_keys",
            "origin": "project_vocabulary",
        }

    vocab_bin = _ensure_vocab_binary(project_dir, env)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=checkpoint_path.parent, prefix=".vocabulary-") as work_dir:
        temporary_destination = Path(work_dir) / checkpoint_path.name
        _log(
            f"Szótár építése a korpuszból: {dataset_path} (cél={VOCAB_SIZE} token, "
            f"korpusz-szelet={VOCAB_CORPUS_BYTES} bájt, morfológiai bizonyíték={VOCAB_ROOT_EVIDENCE})"
        )
        started = time.time()
        vocab_env = env.copy()
        vocab_env["JAIDE_VOCAB_ROOT_EVIDENCE"] = VOCAB_ROOT_EVIDENCE
        _run(
            [
                str(vocab_bin),
                str(dataset_path),
                str(temporary_destination),
                str(VOCAB_SIZE),
                str(VOCAB_CORPUS_BYTES),
            ],
            cwd=project_dir,
            env=vocab_env,
            timeout=VOCAB_TRAIN_TIMEOUT_SEC,
        )
        trained = _vocabulary_token_count(temporary_destination)
        if trained != VOCAB_SIZE:
            raise RuntimeError("A szótárépítés érvénytelen fájlt készített")
        os.replace(temporary_destination, checkpoint_path)
        result: Dict[str, Any] = {
            "source_path": str(dataset_path),
            "destination_path": str(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "token_count": trained,
            "reused": False,
            "format": "numeric_pair_keys",
            "origin": "trained_from_corpus",
            "duration_s": round(time.time() - started, 2),
        }
        result["root_evidence"] = VOCAB_ROOT_EVIDENCE
        anchor_list = _stage_anchor_list(temporary_destination, checkpoint_path)
        if anchor_list is not None:
            result["anchor_list"] = anchor_list
        else:
            _log(
                "A korpusz nem adott morfológiai gyökeret, a szótár anchor-lista nélkül készült; "
                "a tokenizálás a byte-pár rétegre támaszkodik"
            )
        return result


def _anchor_list_path(vocabulary_path: Path) -> Path:
    return vocabulary_path.with_name(vocabulary_path.name + ".anchors")


def _stage_anchor_list(temporary_destination: Path, checkpoint_path: Path) -> Optional[Dict[str, Any]]:
    temporary_anchors = _anchor_list_path(temporary_destination)
    destination = _anchor_list_path(checkpoint_path)
    if not temporary_anchors.is_file() or temporary_anchors.stat().st_size == 0:
        _safe_unlink(temporary_anchors)
        _safe_unlink(destination)
        return None
    data = temporary_anchors.read_bytes()
    os.replace(temporary_anchors, destination)
    return {
        "path": str(destination),
        "bytes": len(data),
        "token_count": data.count(b"\n"),
    }


def _export_anchor_list(train_env: Dict[str, str]) -> Optional[Path]:
    anchors_file = _anchor_list_path(Path(CHECKPOINT_PATH))
    if anchors_file.is_file() and anchors_file.stat().st_size > 0:
        train_env["JAIDE_TOKENIZER_ANCHORS"] = str(anchors_file)
        _log(
            f"Morfológiai anchor-lista átadva a tanításnak: {anchors_file} "
            f"({anchors_file.stat().st_size} bájt)"
        )
        return anchors_file
    train_env.pop("JAIDE_TOKENIZER_ANCHORS", None)
    return None


def _parse_gpu_monitor(text: str) -> Dict[str, Any]:
    samples: Dict[int, Dict[str, List[float]]] = {}
    for row in csv.reader(text.splitlines()):
        if len(row) != 6:
            continue
        try:
            index = int(row[0].strip())
        except ValueError:
            continue
        target = samples.setdefault(index, {
            "utilization_gpu_pct": [],
            "memory_used_mib": [],
            "memory_total_mib": [],
            "power_draw_w": [],
            "clock_sm_mhz": [],
        })
        for key, raw_value in zip(target, row[1:]):
            try:
                value = float(raw_value.strip())
                if math.isfinite(value):
                    target[key].append(value)
            except ValueError:
                pass
    result: Dict[str, Any] = {}
    for index, metrics in samples.items():
        if not any(metrics.values()):
            continue
        result[str(index)] = {
            key: {
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "mean": sum(values) / len(values),
            }
            for key, values in metrics.items()
            if values
        }
    return result


@app.function(
    image=image,
    cpu=(1.0, 2.0),
    memory=(4096, 8192),
    timeout=1800,
    volumes={
        str(DATA_MOUNT_PATH): data_volume,
        str(CHECKPOINT_MOUNT_PATH): checkpoint_volume,
        str(BUILD_MOUNT_PATH): build_volume,
    },
)
def inspect_prepared_state(run_id: int) -> Dict[str, Any]:
    data_volume.reload()
    checkpoint_volume.reload()
    build_volume.reload()

    source_fp = _source_fingerprint(PROJECT_MOUNT_PATH)
    token_dataset_path = Path(TOKEN_DATASET_PATH)
    vocabulary_present = _vocabulary_token_count(Path(CHECKPOINT_PATH)) == VOCAB_SIZE
    if not vocabulary_present:
        raise RuntimeError(f"A betanításhoz szükséges szótár hiányzik vagy érvénytelen: {CHECKPOINT_PATH}")
    dataset_signature = _dataset_signature(source_fp)
    dataset_meta = _verified_dataset(token_dataset_path, dataset_signature)

    dataset_phase: Dict[str, Any] = {
        "dataset_path": str(token_dataset_path),
        "source_dataset_path": str(DATASET_PATH),
        "source": "modal_volume:jaide-bench-data",
        "separate_modal_run": True,
        "reused": True,
    }

    if dataset_meta is None:
        dataset_phase["sample_count"] = 0
        dataset_phase["dataset_bytes"] = 0
        dataset_phase["pretokenized"] = False
        _log(f"A token dataset hiányzik, érvénytelen vagy újraépítést igényel: {token_dataset_path}")
    else:
        dataset_phase["sample_count"] = dataset_signature["sample_count"]
        dataset_phase["dataset_bytes"] = token_dataset_path.stat().st_size
        dataset_phase["pretokenized"] = True
        dataset_phase["maximum_sequence_length"] = dataset_meta["maximum_sequence_length"]
        dataset_phase["vocabulary_size"] = dataset_meta["vocabulary_size"]
        dataset_phase["total_tokens"] = dataset_meta["total_tokens"]
        _log(
            f"A token dataset ellenőrizve: {dataset_phase['sample_count']} minta, "
            f"{dataset_phase['dataset_bytes']} bájt"
        )

    distributed_binary = _find_latest_binary("jaide-distributed-futhark", source_fp)
    inference_binary = _find_latest_binary("jaide-inference-server", source_fp)

    if distributed_binary is None:
        _log("A jelenlegi forrás-ujjlenyomathoz tartozó disztributált bináris nem található")
    else:
        _log(f"Disztributált bináris megtalálva: {distributed_binary}")

    if inference_binary is None:
        _log("A jelenlegi forrás-ujjlenyomathoz tartozó inferencia bináris nem található")
    else:
        _log(f"Inferencia bináris megtalálva: {inference_binary}")

    return {
        "run_id": run_id,
        "source_fingerprint": source_fp,
        "distributed_binary_present": distributed_binary is not None,
        "inference_binary_present": inference_binary is not None,
        "distributed_binary_path": str(distributed_binary) if distributed_binary is not None else "",
        "inference_binary_path": str(inference_binary) if inference_binary is not None else "",
        "vocabulary_present": vocabulary_present,
        "vocabulary_path": CHECKPOINT_PATH,
        "dataset_signature": dataset_signature,
        "phases": {"C_prep_dataset": dataset_phase},
    }


def _build_gpu_binaries(project_dir: str, env: Dict[str, str]) -> Tuple[int, str, float]:
    _log("GPU binárisok fordítása: zig build distributed-futhark inference-server -Dgpu=true")
    return _run(
        [
            "zig",
            "build",
            "distributed-futhark",
            "inference-server",
            "-Dgpu=true",
            "-Doptimize=ReleaseSafe",
        ],
        cwd=project_dir,
        env=env,
        check=False,
        timeout=BUILD_TIMEOUT_SEC,
    )


def _copy_binary(source: Path, destination: Path, fingerprint: str) -> None:
    shutil.copy2(str(source), str(destination))
    os.chmod(str(destination), 0o755)
    _write_fingerprint(destination, fingerprint)


def _stage_available_binaries(
    run_id: int,
    project_dir: str,
    source_fp: str,
    result: Dict[str, Any],
    env: Dict[str, str],
) -> None:
    build_target_dir = BUILD_MOUNT_PATH / f"run_{run_id}"
    build_target_dir.mkdir(parents=True, exist_ok=True)
    dist_dst = build_target_dir / "jaide-distributed-futhark"
    inf_dst = build_target_dir / "jaide-inference-server"

    cached_dist = None if FORCE_REBUILD else _find_latest_binary("jaide-distributed-futhark", source_fp)
    cached_inf = None if FORCE_REBUILD else _find_latest_binary("jaide-inference-server", source_fp)

    if cached_dist is not None and cached_inf is not None:
        _copy_binary(cached_dist, dist_dst, source_fp)
        _copy_binary(cached_inf, inf_dst, source_fp)
        _log(f"Legfrissebb lefordított bináris megtalálva: {cached_dist}")
        _log(f"Legfrissebb inferencia bináris megtalálva: {cached_inf}")
        result["distributed_binary_present"] = True
        result["inference_binary_present"] = True
        result["phases"]["B_gpu_build"] = {
            "returncode": 0,
            "inference_build_returncode": 0,
            "distributed_build_returncode": 0,
            "duration_s": 0.0,
            "reused_binary": str(cached_dist),
        }
        return

    project_distributed = Path(project_dir) / "zig-out" / "bin" / "jaide-distributed-futhark"
    project_inference = Path(project_dir) / "zig-out" / "bin" / "jaide-inference-server"

    returncode, build_output, build_duration = _build_gpu_binaries(project_dir, env)
    result["phases"]["B_gpu_build"] = {
        "returncode": returncode,
        "duration_s": round(build_duration, 2),
        "output_tail": build_output[-4000:],
    }
    if returncode != 0:
        raise RuntimeError(
            "A GPU binárisok fordítása sikertelen "
            "(zig build distributed-futhark inference-server -Dgpu=true):\n"
            + build_output[-4000:]
        )

    if project_distributed.is_file():
        _copy_binary(project_distributed, dist_dst, source_fp)
        result["distributed_binary_present"] = True
        _log(f"Disztributált bináris előkészítve: {dist_dst}")
    else:
        result["distributed_binary_present"] = False
        _log(f"FIGYELMEZTETÉS: a disztributált bináris nem érhető el innen: {project_distributed}")

    if project_inference.is_file():
        _copy_binary(project_inference, inf_dst, source_fp)
        result["inference_binary_present"] = True
        _log(f"Inferencia bináris előkészítve: {inf_dst}")
    else:
        result["inference_binary_present"] = False
        _log(f"FIGYELMEZTETÉS: az inferencia bináris nem érhető el innen: {project_inference}")


@app.function(
    image=image,
    cpu=(CPU_REQUEST, CPU_LIMIT),
    memory=(MEMORY_REQUEST_MB, MEMORY_LIMIT_MB),
    timeout=CPU_TIMEOUT_SEC,
    volumes={
        str(DATA_MOUNT_PATH): data_volume,
        str(CHECKPOINT_MOUNT_PATH): checkpoint_volume,
        str(REPORT_MOUNT_PATH): report_volume,
        str(BUILD_MOUNT_PATH): build_volume,
    },
)
def prepare_cpu(run_id: int, build_only: bool = False) -> Dict[str, Any]:
    build_volume.reload()
    if not build_only:
        data_volume.reload()
        checkpoint_volume.reload()
    with tempfile.TemporaryDirectory(prefix="jaide-build-") as work_dir:
        project_dir = Path(work_dir) / "jaide"
        shutil.copytree(PROJECT_MOUNT_PATH, project_dir)
        return _prepare_cpu(run_id, build_only, str(project_dir))


def _prepare_cpu(run_id: int, build_only: bool, project_dir: str) -> Dict[str, Any]:
    env = os.environ.copy()

    report_dir = REPORT_MOUNT_PATH / f"run_{run_id}"
    report_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "run_id": run_id,
        "report_dir": str(report_dir),
        "phases": {},
    }
    token_dataset_path = Path(TOKEN_DATASET_PATH)

    _log("=" * 70)
    _log(f"CPU ELŐKÉSZÍTÉSI FÁZIS run_id={run_id}")
    _log("=" * 70)

    source_fp = _source_fingerprint(Path(project_dir))
    result["source_fingerprint"] = source_fp
    if build_only:
        _stage_available_binaries(run_id, project_dir, source_fp, result, env)
        build_volume.commit()
        return result

    dataset_path = Path(DATASET_PATH)
    if not dataset_path.is_file() or dataset_path.stat().st_size <= 0:
        raise RuntimeError(
            "A Modal jaide-bench-data volume datasetje hiányzik vagy üres: "
            f"{dataset_path}. A benchmark nem tölt le másik adathalmazt."
        )
    if token_dataset_path.exists() and token_dataset_path.samefile(dataset_path):
        raise RuntimeError("A token dataset és a bemeneti korpusz ugyanarra a fájlra mutat")
    _log(f"Modal volume dataset használata: {dataset_path} ({dataset_path.stat().st_size} bájt)")

    tokenizer_checkpoint = _prepare_vocabulary(dataset_path, project_dir, env)
    if tokenizer_checkpoint["token_count"] != VOCAB_SIZE:
        raise RuntimeError(
            "A rendelkezésre álló szótár mérete nem egyezik a kért JAIDE_BENCH_VOCAB_SIZE értékkel: "
            f"{tokenizer_checkpoint['token_count']} != {VOCAB_SIZE}. "
            "Állítsd a JAIDE_BENCH_VOCAB_SIZE-t a szótár méretére, vagy töröld a szótárt, "
            "hogy újraépüljön a korpuszból."
        )
    checkpoint_volume.commit()
    result["tokenizer_checkpoint"] = tokenizer_checkpoint
    result["vocabulary_size"] = tokenizer_checkpoint["token_count"]
    _log(
        f"Szótár kész ({tokenizer_checkpoint['origin']}): "
        f"{tokenizer_checkpoint['destination_path']} "
        f"({tokenizer_checkpoint['token_count']} token, {tokenizer_checkpoint['bytes']} bájt)"
    )

    _stage_available_binaries(run_id, project_dir, source_fp, result, env)

    dataset_signature = _dataset_signature(source_fp)
    sample_count = dataset_signature["sample_count"]
    if sample_count <= 0:
        raise RuntimeError(f"A korpusz nem tartalmaz feldolgozható mintát: {dataset_path}")
    result["dataset_signature"] = dataset_signature
    existing_dataset_meta = _verified_dataset(token_dataset_path, dataset_signature)
    if existing_dataset_meta is not None:
        result["phases"]["C_prep_dataset"] = {
            "duration_s": 0.0,
            "sample_count": sample_count,
            "dataset_bytes": token_dataset_path.stat().st_size,
            "dataset_path": str(token_dataset_path),
            "source_dataset_path": str(DATASET_PATH),
            "source": "modal_volume:jaide-bench-data",
            "pretokenized": True,
            "reused": True,
            "vocabulary_size": tokenizer_checkpoint["token_count"],
            "maximum_sequence_length": existing_dataset_meta["maximum_sequence_length"],
        }
        _log(
            f"A végleges bináris dataset már létezik és illeszkedik a szótárhoz, "
            f"újrahasználva: {sample_count} minta, {token_dataset_path.stat().st_size} bájt"
        )
        build_volume.commit()
        report_volume.commit()
        return result

    _log("=" * 70)
    _log(f"C-előkészítő fázis: legfeljebb {SAMPLE_CAP} minta előtokenizálása")
    _log("=" * 70)

    token_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    pretokenize_bin = Path(project_dir) / "zig-out" / "bin" / "jaide-pretokenize"
    if not pretokenize_bin.is_file():
        _log("Az előtokenizáló bináris hiányzik, fordítása: zig build pretokenize")
        _run(
            ["zig", "build", "pretokenize", "-Doptimize=ReleaseSafe", "-Dskip-futhark=true"],
            cwd=project_dir,
            env=env,
            timeout=CPU_TIMEOUT_SEC,
        )
    if not pretokenize_bin.is_file():
        raise RuntimeError(f"Az előtokenizáló bináris hiányzik: {pretokenize_bin}")

    if sample_count < SAMPLE_CAP:
        _log(f"A kért {SAMPLE_CAP} minta helyett {sample_count} áll rendelkezésre")
    with tempfile.TemporaryDirectory(dir=token_dataset_path.parent, prefix=".pretokenize-") as work_dir:
        output_tmp = Path(work_dir) / token_dataset_path.name
        sample_count, size, prep_duration = _parallel_pretokenize(
            pretokenize_bin=pretokenize_bin,
            input_path=dataset_path,
            output_tmp=output_tmp,
            vocab_path=Path(CHECKPOINT_PATH),
            max_seq_len=MAX_SEQ_LEN,
            sample_cap=sample_count,
            project_dir=project_dir,
            env=env,
            timeout=PRETOKENIZE_TIMEOUT_SEC,
            stall_timeout=PRETOKENIZE_STALL_TIMEOUT_SEC,
        )
        merged_meta = _read_token_dataset_meta(output_tmp)
        if (
            merged_meta is None
            or merged_meta["total_tokens"] != sample_count * (MAX_SEQ_LEN + 1)
            or merged_meta["vocabulary_size"] != VOCAB_SIZE
            or merged_meta["maximum_sequence_length"] != MAX_SEQ_LEN
        ):
            raise RuntimeError(f"Az előtokenizált dataset fejléce érvénytelen: {output_tmp}")
        if _dataset_signature(source_fp) != dataset_signature:
            raise RuntimeError("A korpusz vagy a szótár megváltozott az előtokenizálás közben")
        manifest = dict(dataset_signature, dataset_sha256=_file_sha256(output_tmp))
        os.replace(output_tmp, token_dataset_path)
        _write_bytes_atomic(
            _dataset_manifest_path(token_dataset_path),
            json.dumps(manifest, sort_keys=True).encode("utf-8"),
        )

    result["phases"]["C_prep_dataset"] = {
        "duration_s": round(prep_duration, 2),
        "sample_count": sample_count,
        "dataset_bytes": size,
        "dataset_path": str(token_dataset_path),
        "source_dataset_path": str(dataset_path),
        "source": "modal_volume:jaide-bench-data",
        "pretokenized": True,
        "vocabulary_size": merged_meta["vocabulary_size"],
        "maximum_sequence_length": merged_meta["maximum_sequence_length"],
    }
    _log(f"Modal volume dataset készen áll: {sample_count} minta, {size} bájt")

    data_volume.commit()
    checkpoint_volume.commit()
    build_volume.commit()
    report_volume.commit()

    _log("=" * 70)
    _log("CPU ELŐKÉSZÍTÉSI FÁZIS BEFEJEZŐDÖTT")
    _log("=" * 70)

    return result


@app.function(
    image=image,
    gpu=GPU_SPEC,
    cpu=(CPU_REQUEST, CPU_LIMIT),
    memory=(MEMORY_REQUEST_MB, MEMORY_LIMIT_MB),
    timeout=TIMEOUT_SEC,
    volumes={
        str(DATA_MOUNT_PATH): data_volume,
        str(CHECKPOINT_MOUNT_PATH): checkpoint_volume,
        str(REPORT_MOUNT_PATH): report_volume,
        str(BUILD_MOUNT_PATH): build_volume,
    },
)
def run_gpu_train_and_infer(
    run_id: int,
    prep_result: Dict[str, Any],
) -> Dict[str, Any]:
    project_dir = str(PROJECT_MOUNT_PATH)
    env = os.environ.copy()

    build_volume.reload()
    data_volume.reload()
    checkpoint_volume.reload()

    report_dir = REPORT_MOUNT_PATH / f"run_{run_id}"
    report_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "run_id": run_id,
        "gpu_spec": GPU_SPEC,
        "model_dim": MODEL_DIM,
        "num_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "sample_cap": SAMPLE_CAP,
        "max_seq_len": MAX_SEQ_LEN,
        "learning_rate": LEARNING_RATE,
        "vocab_size": VOCAB_SIZE,
        "spectral_norm_target": SPECTRAL_NORM_TARGET,
        "spectral_power_iterations": SPECTRAL_POWER_ITERATIONS,
        "seed_offset": SEED_OFFSET,
        "grad_mean": GRAD_MEAN,
        "normalized_gradient_flow": NORMALIZED_GRADIENT_FLOW,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "sfd_trust_ratio": SFD_TRUST_RATIO,
        "sfd_weight_floor": SFD_WEIGHT_FLOOR,
        "spectral_interval": SPECTRAL_INTERVAL,
        "logdet_weight": LOGDET_WEIGHT,
        "volume_weight": VOLUME_WEIGHT,
        "prediction_weight": PREDICTION_WEIGHT,
        "reconstruction_weight": RECONSTRUCTION_WEIGHT,
        "phase_a_prediction_weight": PHASE_A_PREDICTION_WEIGHT,
        "reconstruction_noise": RECONSTRUCTION_NOISE,
        "angular_weight": ANGULAR_WEIGHT,
        "angular_margin": ANGULAR_MARGIN,
        "norm_stability_weight": NORM_STABILITY_WEIGHT,
        "rsf_spectral_interval": RSF_SPECTRAL_INTERVAL,
        "embedding_spectral_target": EMBEDDING_SPECTRAL_TARGET,
        "embedding_rms_target": EMBEDDING_RMS_TARGET,
        "clip_min": CLIP_MIN,
        "clip_max": CLIP_MAX,
        "checkpoint_path": CHECKPOINT_PATH,
        "checkpoint_version": CHECKPOINT_VERSION,
        "reasoning_cycles": REASONING_CYCLES,
        "relational_pass_interval": RELATIONAL_PASS_INTERVAL,
        "phases": {},
    }

    _log("=" * 70)
    _log(f"GPU FÁZIS INDÍTÁSA gpu={GPU_SPEC} run_id={run_id}")
    _log("=" * 70)
    gpu_phase_start = time.time()

    _run(["nvidia-smi"], cwd=project_dir, env=env, check=False, timeout=30)
    _run(["lscpu"], cwd=project_dir, env=env, check=False, timeout=10)

    build_source_dir = BUILD_MOUNT_PATH / f"run_{run_id}"
    distributed_bin_src = build_source_dir / "jaide-distributed-futhark"
    inference_bin_src = build_source_dir / "jaide-inference-server"

    source_fp = _source_fingerprint(Path(project_dir))
    result["source_fingerprint"] = source_fp
    if prep_result.get("source_fingerprint") != source_fp:
        raise RuntimeError("Az előkészítés és a GPU-futtatás forrása eltér")
    if not _fingerprint_matches(distributed_bin_src, source_fp):
        distributed_bin_src = _find_latest_binary("jaide-distributed-futhark", source_fp)
    if not _fingerprint_matches(inference_bin_src, source_fp):
        inference_bin_src = _find_latest_binary("jaide-inference-server", source_fp)
    if distributed_bin_src is None or inference_bin_src is None:
        raise RuntimeError("Hiányzik az aktuális forráshoz tartozó tanító- vagy inferenciabináris")

    distributed_bin = Path("/tmp/jaide-distributed-futhark")
    inference_bin = Path("/tmp/jaide-inference-server")
    for source, destination in ((distributed_bin_src, distributed_bin), (inference_bin_src, inference_bin)):
        shutil.copy2(source, destination)
        destination.chmod(0o755)
        _log(f"Bináris betöltve: {source} -> {destination}")

    dataset_path = TOKEN_DATASET_PATH
    dataset_signature = _dataset_signature(source_fp)
    if (
        prep_result.get("dataset_signature") != dataset_signature
        or _verified_dataset(Path(dataset_path), dataset_signature) is None
    ):
        raise RuntimeError(f"A token dataset, a korpusz vagy a szótár megváltozott: {dataset_path}")
    sample_count = dataset_signature["sample_count"]

    checkpoint_output_dir = CHECKPOINT_MOUNT_PATH / f"run_{run_id}"
    checkpoint_output_dir.mkdir(parents=True, exist_ok=True)

    if sample_count <= 0:
        raise RuntimeError("A betanításhoz legalább egy minta szükséges")
    _log("=" * 70)
    _log(f"C FÁZIS: BETANÍTÁS ({sample_count} minta, {EPOCHS} epocha, dim={MODEL_DIM})")
    _log("=" * 70)

    train_env = env.copy()
    train_env["WORLD_SIZE"] = str(NUM_GPUS)
    train_env["MASTER_ADDR"] = MASTER_ADDR
    train_env["MASTER_PORT"] = MASTER_PORT
    train_env["JAIDE_EPOCHS"] = str(EPOCHS)
    train_env["JAIDE_DATASET"] = str(dataset_path)
    train_env["JAIDE_CORPUS_PATH"] = DATASET_PATH
    train_env["JAIDE_CHECKPOINT_OUTPUT_DIR"] = str(checkpoint_output_dir)
    train_env["JAIDE_MODEL_DIM"] = str(MODEL_DIM)
    train_env["JAIDE_LAYERS"] = str(NUM_LAYERS)
    train_env["JAIDE_BATCH_SIZE"] = str(BATCH_SIZE)
    nccl_id_path = f"/tmp/jaide_nccl_id_{run_id}"
    train_env["JAIDE_NCCL_ID_PATH"] = nccl_id_path
    train_env["JAIDE_TOTAL_SAMPLES"] = str(sample_count)
    train_env["JAIDE_MAX_SAMPLES"] = str(min(sample_count, SAMPLE_CAP))
    train_env["JAIDE_MAX_SEQ_LEN"] = str(MAX_SEQ_LEN)
    train_env["JAIDE_LEARNING_RATE"] = LEARNING_RATE
    train_env["JAIDE_VOCAB_SIZE"] = str(VOCAB_SIZE)
    train_env["JAIDE_TOKENIZER_VOCAB"] = CHECKPOINT_PATH
    train_env["JAIDE_SPECTRAL_NORM_TARGET"] = SPECTRAL_NORM_TARGET
    train_env["JAIDE_SPECTRAL_POWER_ITERATIONS"] = str(SPECTRAL_POWER_ITERATIONS)
    train_env["JAIDE_SEED_OFFSET"] = str(SEED_OFFSET)
    train_env["JAIDE_GRAD_MEAN"] = GRAD_MEAN
    train_env["JAIDE_NORMALIZED_GRADIENT_FLOW"] = NORMALIZED_GRADIENT_FLOW
    train_env["JAIDE_GRADIENT_CLIP_NORM"] = GRADIENT_CLIP_NORM
    train_env["JAIDE_SFD_TRUST_RATIO"] = SFD_TRUST_RATIO
    train_env["JAIDE_SFD_WEIGHT_FLOOR"] = SFD_WEIGHT_FLOOR
    train_env["JAIDE_SPECTRAL_INTERVAL"] = str(SPECTRAL_INTERVAL)
    train_env["JAIDE_LOGDET_WEIGHT"] = LOGDET_WEIGHT
    if VOLUME_WEIGHT:
        train_env["JAIDE_VOLUME_WEIGHT"] = VOLUME_WEIGHT
    train_env["JAIDE_PREDICTION_WEIGHT"] = PREDICTION_WEIGHT
    train_env["JAIDE_RECONSTRUCTION_WEIGHT"] = RECONSTRUCTION_WEIGHT
    train_env["JAIDE_PHASE_A_PREDICTION_WEIGHT"] = PHASE_A_PREDICTION_WEIGHT
    train_env["JAIDE_RECONSTRUCTION_NOISE"] = RECONSTRUCTION_NOISE
    train_env["JAIDE_ANGULAR_WEIGHT"] = ANGULAR_WEIGHT
    train_env["JAIDE_ANGULAR_MARGIN"] = ANGULAR_MARGIN
    train_env["JAIDE_NORM_STABILITY_WEIGHT"] = NORM_STABILITY_WEIGHT
    train_env["JAIDE_RSF_SPECTRAL_INTERVAL"] = str(RSF_SPECTRAL_INTERVAL)
    train_env["JAIDE_EMBEDDING_SPECTRAL_TARGET"] = EMBEDDING_SPECTRAL_TARGET
    train_env["JAIDE_EMBEDDING_RMS_TARGET"] = EMBEDDING_RMS_TARGET
    train_env["JAIDE_CLIP_MIN"] = CLIP_MIN
    train_env["JAIDE_CLIP_MAX"] = CLIP_MAX
    train_env["JAIDE_CHECKPOINT_VERSION"] = str(CHECKPOINT_VERSION)
    train_env["JAIDE_CHECKPOINT_INTERVAL_EPOCHS"] = str(CHECKPOINT_INTERVAL_EPOCHS)
    if RESUME_CHECKPOINT:
        train_env["JAIDE_RESUME_CHECKPOINT"] = RESUME_CHECKPOINT
    train_env["JAIDE_TOKENIZER_LANGUAGE"] = "english"
    train_env["JAIDE_REASONING_CYCLES"] = str(REASONING_CYCLES)
    train_env["JAIDE_RELATIONAL_PASS_INTERVAL"] = str(RELATIONAL_PASS_INTERVAL)
    train_env["JAIDE_RECONSTRUCTION_ALPHA"] = RECONSTRUCTION_ALPHA
    train_env["JAIDE_PHASE_A_STEPS"] = str(PHASE_A_STEPS)
    train_env["JAIDE_PHASE_B_STEPS"] = str(PHASE_B_STEPS)
    train_env["JAIDE_SHUFFLE_TARGET_CONTROL"] = SHUFFLE_TARGET_CONTROL
    train_env["JAIDE_TARGET_SOURCE_FROZEN"] = TARGET_SOURCE_FROZEN
    train_env["JAIDE_SPECTRAL_DEPTH_COMPENSATION"] = SPECTRAL_DEPTH_COMPENSATION
    train_env["JAIDE_SKIP_KNOWLEDGE_GRAPH"] = SKIP_KNOWLEDGE_GRAPH
    train_env["JAIDE_GRAPH_CHUNK_SIZE"] = GRAPH_CHUNK_SIZE
    train_env["JAIDE_INIT_SPECTRAL_ITERS"] = INIT_SPECTRAL_ITERS
    train_env["JAIDE_FUTHARK_UNIFIED_MEMORY"] = "0"
    _export_anchor_list(train_env)
    train_env["JAIDE_VOCAB_READY"] = "1"
    train_env["NCCL_DEBUG"] = NCCL_DEBUG
    train_env["NCCL_IB_DISABLE"] = NCCL_IB_DISABLE
    train_env["NCCL_SOCKET_IFNAME"] = NCCL_SOCKET_IFNAME
    train_env["NCCL_P2P_DISABLE"] = "0"
    train_env["NCCL_SHM_DISABLE"] = "0"
    train_env["NCCL_NVLS_ENABLE"] = "0"
    train_env["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER
    train_env["JAIDE_RELATIONAL_FAST"] = JAIDE_RELATIONAL_FAST
    futhark_cache_path = checkpoint_output_dir / f"futhark_gpu_cache_{source_fp[:20]}.bin"
    train_env["JAIDE_FUTHARK_CACHE"] = str(futhark_cache_path)

    _clear_rank_coordination_files(nccl_id_path)

    training_command = [str(distributed_bin)]
    if NCU_ENABLE:
        ncu_path = shutil.which("ncu")
        if not ncu_path:
            raise RuntimeError("JAIDE_BENCH_NCU=1 de az ncu eszköz nem található a rendszerben")
        training_command = [
            ncu_path,
            "--target-processes",
            "all",
            "--csv",
            "--page",
            "raw",
            "--launch-count",
            "20",
            "--metrics",
            "sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum",
            str(distributed_bin),
        ]
    monitor_path = Path("/tmp") / f"jaide_gpu_monitor_{run_id}.csv"
    monitor_file = monitor_path.open("w", encoding="utf-8")
    monitor_process = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm",
            "--format=csv,noheader,nounits",
            "-lms",
            "500",
        ],
        stdout=monitor_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    t0 = time.time()
    watchdog_error: Optional[str] = None
    try:
        rc_c, out_c, _ = _run_multirank(
            cmd=training_command,
            cwd=project_dir,
            base_env=train_env,
            num_gpus=NUM_GPUS,
            nccl_id_path=nccl_id_path,
            timeout=min(72000, TIMEOUT_SEC - INFERENCE_STARTUP_TIMEOUT_SEC - 90),
            init_deadline_sec=INIT_DEADLINE_SEC,
            idle_watchdog_sec=IDLE_WATCHDOG_SEC,
        )
    except RuntimeError as exc:
        rc_c = 1
        out_c = str(exc)
        watchdog_error = str(exc)
        _log(f"Betanítási watchdog: {exc}")
    finally:
        _terminate_process_group(monitor_process)
        monitor_process.wait()
        monitor_file.close()
    phase_c_duration = time.time() - t0
    training_succeeded = rc_c == 0
    training_failure_class = _classify_training_failure(out_c, watchdog_error is not None, "[Step " in out_c)
    gpu_monitor_text = monitor_path.read_text(encoding="utf-8") if monitor_path.exists() else ""
    gpu_monitor_metrics = _parse_gpu_monitor(gpu_monitor_text)
    _write_report(report_dir, "phase_c_gpu_monitor.csv", gpu_monitor_text)

    loss_curve: List[Tuple[int, float]] = []
    recon_curve: List[Tuple[int, float]] = []
    source_rms_curve: List[Tuple[int, float]] = []
    epoch_metrics: List[Dict[str, Any]] = []
    timing_keys = (
        "dataset_ms",
        "tokenizer_ms",
        "model_compile_initialization_ms",
        "graph_ms",
        "startup_total_ms",
        "spectral_ms",
        "relational_ms",
        "reduction_update_ms",
        "capture_ms",
        "write_ms",
        "step_total_ms",
    )
    timing_samples: Dict[str, List[int]] = {key: [] for key in timing_keys}
    throughput_samples: List[Tuple[int, int]] = []
    for line in out_c.splitlines():
        for timing_key in timing_keys:
            marker = timing_key + "="
            if marker in line:
                try:
                    timing_samples[timing_key].append(int(line.split(marker, 1)[1].split()[0]))
                except (ValueError, IndexError):
                    pass
        if "global_tokens=" in line and "step_total_ms=" in line:
            try:
                token_count = int(line.split("global_tokens=", 1)[1].split()[0])
                step_time_ms = int(line.split("step_total_ms=", 1)[1].split()[0])
                if token_count > 0 and step_time_ms > 0:
                    throughput_samples.append((token_count, step_time_ms))
            except (ValueError, IndexError):
                pass
        if "[Step " in line and "Loss:" in line:
            try:
                s_part = line.split("[Step ")[1].split("]")[0].strip()
                step_index = int(s_part)
                l_part = line.split("Loss:")[1].strip().split()[0]
                loss_curve.append((step_index, float(l_part)))
            except (ValueError, IndexError):
                continue
            if "Recon:" in line:
                try:
                    r_part = line.split("Recon:")[1].strip().split()[0]
                    recon_curve.append((step_index, float(r_part)))
                except (ValueError, IndexError):
                    pass
            if "SourceRMS:" in line:
                try:
                    rms_part = line.split("SourceRMS:")[1].strip().split()[0]
                    source_rms_curve.append((step_index, float(rms_part)))
                except (ValueError, IndexError):
                    pass
        if "[Epoch " in line and "Loss:" in line and "Time:" in line:
            try:
                epoch_line = line.split("[Epoch ", 1)[1]
                after_bracket = epoch_line.split("]", 1)[1]
                loss_str = after_bracket.split("Loss:")[1].split("|")[0].strip()
                time_str = after_bracket.split("Time:")[1].strip().rstrip("s")
                epoch_metrics.append(
                    {
                        "loss": float(loss_str),
                        "time_s": float(time_str),
                    }
                )
            except (ValueError, IndexError):
                pass

    metrics_path = checkpoint_output_dir / "training_metrics.json"
    training_metrics_json: Optional[Dict[str, Any]] = None
    if metrics_path.exists():
        try:
            metrics_text = metrics_path.read_text(encoding="utf-8")
            training_metrics_json = json.loads(metrics_text)
            _write_report(report_dir, "training_metrics.json", metrics_text)
        except (json.JSONDecodeError, OSError):
            pass

    result["phases"]["C_training_convergence"] = {
        "returncode": rc_c,
        "duration_s": round(phase_c_duration, 2),
        "sample_count": sample_count,
        "loss_curve_length": len(loss_curve),
        "first_loss": loss_curve[0][1] if loss_curve else None,
        "last_loss": loss_curve[-1][1] if loss_curve else None,
        "recon_curve_length": len(recon_curve),
        "first_recon": recon_curve[0][1] if recon_curve else None,
        "last_recon": recon_curve[-1][1] if recon_curve else None,
        "recon_converged": (len(recon_curve) >= 2 and recon_curve[-1][1] < recon_curve[0][1]) if recon_curve else False,
        "first_source_rms": source_rms_curve[0][1] if source_rms_curve else None,
        "last_source_rms": source_rms_curve[-1][1] if source_rms_curve else None,
        "source_collapse_suspected": (
            len(source_rms_curve) >= 2
            and source_rms_curve[0][1] > 0.0
            and source_rms_curve[-1][1] < source_rms_curve[0][1] * 0.5
        ) if source_rms_curve else False,
        "num_gpus": NUM_GPUS,
        "reconstruction_alpha": RECONSTRUCTION_ALPHA,
        "phase_a_steps": PHASE_A_STEPS,
        "phase_b_steps": PHASE_B_STEPS,
        "shuffle_target_control": SHUFFLE_TARGET_CONTROL,
        "effective_batch_size": BATCH_SIZE * NUM_GPUS,
        "epoch_metrics": epoch_metrics,
        "training_metrics_json": training_metrics_json,
        "gpu_monitor": gpu_monitor_metrics,
        "gpu_telemetry_available": bool(gpu_monitor_metrics),
        "gpu_memory_telemetry_available": bool(gpu_monitor_metrics) and all(
            "memory_used_mib" in metrics and metrics["memory_used_mib"].get("count", 0) > 0
            for metrics in gpu_monitor_metrics.values()
        ),
        "ncu_enabled": NCU_ENABLE,
        "ncu_occupancy_metric_present": ("sm__warps_active.avg.pct_of_peak_sustained_active" in out_c) if NCU_ENABLE else None,
        "sampled_tokens_per_second": (
            sum(tokens for tokens, _ in throughput_samples) * 1000.0 /
            sum(milliseconds for _, milliseconds in throughput_samples)
        ) if throughput_samples else None,
        "timing_ms": {
            key: {
                "count": len(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "mean": (sum(values) / len(values)) if values else None,
            }
            for key, values in timing_samples.items()
        },
        "converged": (len(loss_curve) >= 2 and loss_curve[-1][1] < loss_curve[0][1]) if loss_curve else False,
        "failure_class": training_failure_class,
        "watchdog_error": watchdog_error,
        "reached_step_one": any(step == 1 for step, _ in loss_curve),
    }
    _write_report(report_dir, "phase_c_training.log", out_c)
    _write_report(
        report_dir,
        "phase_c_loss_curve.jsonl",
        "\n".join(json.dumps({"step": s, "loss": l}) for s, l in loss_curve),
    )
    _write_report(
        report_dir,
        "phase_c_recon_curve.jsonl",
        "\n".join(json.dumps({"step": s, "recon": r}) for s, r in recon_curve),
    )
    _write_report(
        report_dir,
        "phase_c_source_rms_curve.jsonl",
        "\n".join(json.dumps({"step": s, "source_rms": v}) for s, v in source_rms_curve),
    )
    checkpoint_volume.commit()

    if not training_succeeded:
        result["phases"]["D_inference"] = {
            "skipped": "A betanítás nem fejeződött be sikeresen; a régi checkpoint tesztelése elutasítva",
            "server_up": False,
        }
    else:
        _log("=" * 70)
        _log("D FÁZIS: INFERENCIA SZERVER FÜSTTESZT")
        _log("=" * 70)

        model_candidates = list(checkpoint_output_dir.glob("epoch_*/model.ckpt"))
        newest_model = max(
            model_candidates,
            key=lambda path: int(path.parent.name.removeprefix("epoch_")),
            default=None,
        )
        model_path = str(newest_model) if newest_model is not None else None
        _log(f"Kiválasztott friss modellfájl: {model_path}")

        if not model_path:
            result["phases"]["D_inference"] = {
                "error": "A betanítás lefutott, de nem generált friss model.ckpt fájlt",
                "server_up": False,
            }
        else:
            inf_env = env.copy()
            inf_env["JAIDE_MODEL_PATH"] = model_path
            inf_env.setdefault("NCCL_DEBUG", "WARN")

            srv_log_path = report_dir / "phase_d_server.log"
            with open(srv_log_path, "w", encoding="utf-8") as srv_f:
                srv_proc = subprocess.Popen(
                    [str(inference_bin), "--port", "8080", "--host", "127.0.0.1", "--allow-anonymous"],
                    cwd=project_dir,
                    env=inf_env,
                    stdout=srv_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

                try:
                    server_up = False
                    health_json = ""
                    deadline = time.monotonic() + INFERENCE_STARTUP_TIMEOUT_SEC
                    while srv_proc.poll() is None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        response = subprocess.run(
                            [
                                "curl", "--silent", "--show-error", "--fail",
                                "--noproxy", "*", "--max-time", str(min(remaining, 2.0)),
                                "http://127.0.0.1:8080/v1/health",
                            ],
                            capture_output=True,
                            check=False,
                        )
                        if response.returncode == 0:
                            health_json = response.stdout.decode("utf-8", errors="replace")
                            try:
                                parsed_health = json.loads(health_json)
                            except json.JSONDecodeError:
                                parsed_health = None
                            if (
                                isinstance(parsed_health, dict)
                                and parsed_health.get("status") == "healthy"
                                and parsed_health.get("model_loaded") is True
                            ):
                                server_up = True
                                break
                        time.sleep(max(0.0, min(0.5, deadline - time.monotonic())))

                    if not server_up:
                        try:
                            server_log = srv_log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                        except OSError:
                            server_log = ""
                        result["phases"]["D_inference"] = {
                            "error": "Az állapot-végpont nem jelzett betöltött modellt",
                            "server_up": False,
                            "health": health_json,
                            "server_log_tail": server_log,
                            "model_path": model_path,
                        }
                    else:
                        _log(f"Szerver állapot rendben: {health_json}")

                        prompt = "The reversible sparse flow model demonstrates"
                        req_body = json.dumps({"text": prompt, "max_tokens": 20})
                        inference_response_path = Path("/tmp/inference.json")
                        _safe_unlink(inference_response_path)
                        t0 = time.time()
                        rc_i, out_i, _ = _run(
                            [
                                "curl",
                                "-sS",
                                "--noproxy",
                                "*",
                                "--max-time",
                                "59",
                                "-o",
                                str(inference_response_path),
                                "-w",
                                "%{http_code}",
                                "-X",
                                "POST",
                                "-H",
                                "Content-Type: application/json",
                                "-d",
                                req_body,
                                "http://127.0.0.1:8080/v1/inference",
                            ],
                            cwd=project_dir,
                            env=inf_env,
                            check=False,
                            timeout=60,
                        )
                        inference_duration = time.time() - t0
                        response_body = (
                            inference_response_path.read_text(encoding="utf-8", errors="replace")
                            if inference_response_path.exists()
                            else ""
                        )

                        parsed: Optional[Dict[str, Any]] = None
                        try:
                            parsed_candidate = json.loads(response_body)
                            if isinstance(parsed_candidate, dict):
                                parsed = parsed_candidate
                        except json.JSONDecodeError:
                            pass

                        generated_tokens: List[int] = []
                        generated_text_value = ""
                        if isinstance(parsed, dict):
                            raw_tokens = parsed.get("tokens")
                            if isinstance(raw_tokens, list) and all(
                                type(token) is int and 0 <= token < VOCAB_SIZE for token in raw_tokens
                            ):
                                generated_tokens = raw_tokens
                            raw_text = parsed.get("text")
                            if isinstance(raw_text, str):
                                generated_text_value = raw_text

                        distinct_tokens = len(set(generated_tokens))
                        non_reserved = [t for t in generated_tokens if t >= 4]
                        inference_http_status = out_i.strip()
                        smoke_ok = (
                            rc_i == 0 and inference_http_status == "200"
                            and 0 < len(generated_tokens) <= 20
                            and bool(non_reserved)
                        )

                        result["phases"]["D_inference"] = {
                            "returncode": rc_i,
                            "http_status": inference_http_status,
                            "duration_s": round(inference_duration, 2),
                            "health": health_json,
                            "prompt": prompt,
                            "response_body": response_body,
                            "response_parsed": parsed,
                            "server_up": True,
                            "model_path": model_path,
                            "generated_token_count": len(generated_tokens),
                            "generated_distinct_tokens": distinct_tokens,
                            "generated_non_reserved_count": len(non_reserved),
                            "generated_text_length": len(generated_text_value),
                            "generation_produced_output": len(generated_tokens) > 0,
                            "generation_is_degenerate": len(generated_tokens) > 1 and distinct_tokens <= 1,
                            "smoke_passed": smoke_ok,
                        }
                        if not smoke_ok:
                            result["phases"]["D_inference"]["error"] = "Az inferencia végpont nem adott sikeres HTTP 200 választ érvényes generált tokenekkel"
                        _write_report(report_dir, "phase_d_inference.log", response_body)
                finally:
                    _terminate_process_group(srv_proc)

    training_phase = result.get("phases", {}).get("C_training_convergence", {})
    inference_phase = result.get("phases", {}).get("D_inference", {})
    result["verified_success"] = (
        training_phase.get("returncode") == 0
        and training_phase.get("gpu_telemetry_available") is True
        and training_phase.get("gpu_memory_telemetry_available") is True
        and training_phase.get("sampled_tokens_per_second") is not None
        and inference_phase.get("smoke_passed") is True
        and (not NCU_ENABLE or training_phase.get("ncu_occupancy_metric_present") is True)
    )
    gpu_phase_duration = time.time() - gpu_phase_start
    result["gpu_phase_duration_s"] = round(gpu_phase_duration, 2)
    _log("=" * 70)
    _log(f"GPU FÁZIS BEFEJEZŐDÖTT (időtartam={gpu_phase_duration:.2f}s)")
    _log("=" * 70)

    summary_json = json.dumps(result, indent=2, default=str)
    _write_report(report_dir, "gpu_phase_summary.json", summary_json)
    report_volume.commit()

    return result


def _validate_settings() -> None:
    if RUN_MODE not in {"all", "prep", "train", "build"}:
        raise ValueError("A JAIDE_BENCH_RUN_MODE értéke csak all, prep, train vagy build lehet")
    if MODEL_DIM <= 0 or MODEL_DIM % 2 != 0:
        raise ValueError("A JAIDE_BENCH_MODEL_DIM értékének pozitív páros számnak kell lennie")
    if NUM_LAYERS <= 0:
        raise ValueError("A JAIDE_BENCH_LAYERS értékének pozitívnak kell lennie")
    if BATCH_SIZE <= 0:
        raise ValueError("A JAIDE_BENCH_BATCH értékének pozitívnak kell lennie")
    if EPOCHS <= 0:
        raise ValueError("A JAIDE_BENCH_EPOCHS értékének pozitívnak kell lennie")
    if SAMPLE_CAP <= 0:
        raise ValueError("A JAIDE_BENCH_SAMPLE_CAP értékének pozitívnak kell lennie")
    if MAX_SEQ_LEN <= 0:
        raise ValueError("A JAIDE_BENCH_MAX_SEQ_LEN értékének pozitívnak kell lennie")
    if REASONING_CYCLES <= 0:
        raise ValueError("A JAIDE_BENCH_REASONING_CYCLES értékének pozitívnak kell lennie")
    if RELATIONAL_PASS_INTERVAL <= 0:
        raise ValueError("A JAIDE_BENCH_RELATIONAL_PASS_INTERVAL értékének pozitívnak kell lennie")
    if NUM_GPUS <= 0:
        raise ValueError("A JAIDE_BENCH_NUM_GPUS értékének pozitív egész számnak kell lennie")
    if NUM_GPUS != ALLOCATED_GPU_COUNT:
        raise ValueError("A JAIDE_BENCH_NUM_GPUS értékének egyeznie kell a megadott GPU számmal")
    if CHECKPOINT_INTERVAL_EPOCHS < 0:
        raise ValueError("A JAIDE_BENCH_CHECKPOINT_INTERVAL_EPOCHS nem lehet negatív")
    if INFERENCE_STARTUP_TIMEOUT_SEC <= 0:
        raise ValueError("A JAIDE_INFERENCE_STARTUP_TIMEOUT értékének pozitívnak kell lennie")
    if PRETOKENIZE_TIMEOUT_SEC <= 0:
        raise ValueError("A JAIDE_BENCH_PRETOKENIZE_TIMEOUT értékének pozitívnak kell lennie")
    if PRETOKENIZE_STALL_TIMEOUT_SEC <= 0:
        raise ValueError("A JAIDE_BENCH_PRETOKENIZE_STALL értékének pozitívnak kell lennie")
    if PRETOKENIZE_STALL_TIMEOUT_SEC >= PRETOKENIZE_TIMEOUT_SEC:
        raise ValueError("A JAIDE_BENCH_PRETOKENIZE_STALL értékének kisebbnek kell lennie a teljes időkorlátnál")
    if VOCAB_TRAIN_TIMEOUT_SEC <= 0:
        raise ValueError("A JAIDE_BENCH_VOCAB_TIMEOUT értékének pozitívnak kell lennie")
    if VOCAB_CORPUS_BYTES <= 0:
        raise ValueError("A JAIDE_BENCH_VOCAB_CORPUS_BYTES értékének pozitívnak kell lennie")
    if BUILD_TIMEOUT_SEC <= 0:
        raise ValueError("A JAIDE_BENCH_BUILD_TIMEOUT értékének pozitívnak kell lennie")
    try:
        reconstruction_alpha_value = float(RECONSTRUCTION_ALPHA)
    except ValueError as exc:
        raise ValueError("A JAIDE_BENCH_RECONSTRUCTION_ALPHA értékének 0.0 és 1.0 közötti lebegőpontos számnak kell lennie") from exc
    if not 0.0 <= reconstruction_alpha_value <= 1.0:
        raise ValueError("A JAIDE_BENCH_RECONSTRUCTION_ALPHA értékének 0.0 és 1.0 közötti lebegőpontos számnak kell lennie")
    if PHASE_A_STEPS < 0:
        raise ValueError("A JAIDE_BENCH_PHASE_A_STEPS nem lehet negatív")
    if PHASE_B_STEPS < 0:
        raise ValueError("A JAIDE_BENCH_PHASE_B_STEPS nem lehet negatív")
    if SHUFFLE_TARGET_CONTROL not in ("0", "1", "true", "false"):
        raise ValueError("A JAIDE_BENCH_SHUFFLE_TARGET_CONTROL értéke csak 0, 1, true vagy false lehet")
    if TARGET_SOURCE_FROZEN not in ("0", "1", "true", "false"):
        raise ValueError("A JAIDE_BENCH_TARGET_SOURCE_FROZEN értéke csak 0, 1, true vagy false lehet")
    if SPECTRAL_DEPTH_COMPENSATION not in ("0", "1", "true", "false"):
        raise ValueError("A JAIDE_BENCH_SPECTRAL_DEPTH_COMPENSATION értéke csak 0, 1, true vagy false lehet")
    if GRAD_MEAN not in ("0", "1", "true", "false"):
        raise ValueError("A JAIDE_BENCH_GRAD_MEAN értéke csak 0, 1, true vagy false lehet")
    if NORMALIZED_GRADIENT_FLOW not in ("0", "1", "true", "false"):
        raise ValueError("A JAIDE_BENCH_NORMALIZED_GRADIENT_FLOW értéke csak 0, 1, true vagy false lehet")
    if SPECTRAL_INTERVAL <= 0:
        raise ValueError("A JAIDE_BENCH_SPECTRAL_INTERVAL értékének pozitívnak kell lennie")
    if INIT_DEADLINE_SEC <= 0:
        raise ValueError("A JAIDE_BENCH_INIT_DEADLINE értékének pozitívnak kell lennie")
    if IDLE_WATCHDOG_SEC <= 0:
        raise ValueError("A JAIDE_BENCH_IDLE_WATCHDOG értékének pozitívnak kell lennie")
    if SKIP_KNOWLEDGE_GRAPH not in ("0", "1", "true", "false"):
        raise ValueError("A JAIDE_BENCH_SKIP_KNOWLEDGE_GRAPH értéke csak 0, 1, true vagy false lehet")
    if int(GRAPH_CHUNK_SIZE) <= 0:
        raise ValueError("A JAIDE_BENCH_GRAPH_CHUNK_SIZE értékének pozitívnak kell lennie")
    if int(INIT_SPECTRAL_ITERS) < 0:
        raise ValueError("A JAIDE_BENCH_INIT_SPECTRAL_ITERS nem lehet negatív")
    for name, raw_value, lower, upper in (
        ("JAIDE_BENCH_GRADIENT_CLIP_NORM", GRADIENT_CLIP_NORM, 0.0, None),
        ("JAIDE_BENCH_SFD_TRUST_RATIO", SFD_TRUST_RATIO, 0.0, 1.0),
        ("JAIDE_BENCH_SFD_WEIGHT_FLOOR", SFD_WEIGHT_FLOOR, 0.0, None),
    ):
        value = float(raw_value)
        if not math.isfinite(value) or value <= lower or (upper is not None and value > upper):
            raise ValueError(f"A(z) {name} értéke a megengedett tartományon kívül esik")
    logdet_weight_value = float(LOGDET_WEIGHT)
    if not math.isfinite(logdet_weight_value):
        raise ValueError("A JAIDE_BENCH_LOGDET_WEIGHT értékének véges számnak kell lennie")
    learning_rate_value = float(LEARNING_RATE)
    if not math.isfinite(learning_rate_value) or learning_rate_value <= 0.0:
        raise ValueError("A JAIDE_BENCH_LR értékének véges és pozitív számnak kell lennie")

    if VOCAB_SIZE <= 260:
        raise ValueError("A JAIDE_BENCH_VOCAB_SIZE értékének 260-nál nagyobbnak kell lennie")
    if PRETOKENIZE_WORKERS <= 0:
        raise ValueError("A JAIDE_BENCH_PRETOKENIZE_WORKERS értékének pozitívnak kell lennie")
    if Path(DATASET_PATH).resolve() == Path(TOKEN_DATASET_PATH).resolve():
        raise ValueError("A token dataset és a bemeneti korpusz útvonalának különböznie kell")
    if RUN_MODE in {"all", "train"}:
        if CHECKPOINT_INTERVAL_EPOCHS == 0:
            raise ValueError("Az inferenciateszthez a checkpoint mentésnek engedélyezettnek kell lennie")
        if TIMEOUT_SEC <= INFERENCE_STARTUP_TIMEOUT_SEC + 90:
            raise ValueError("A GPU időkeret nem elegendő a betanításhoz és az inferenciához")


@app.local_entrypoint()
def main() -> None:
    _validate_settings()
    run_id = time.time_ns()
    _log(f"Futtatás indítása run_id={run_id}")

    if RUN_MODE == "train":
        _log("A dataset és a GPU binárisok ellenőrzése a felcsatolt Modal volume-okban")
        prep_result = inspect_prepared_state.remote(run_id)
        print("\n" + "=" * 70)
        print("MEGLÉVŐ ELŐKÉSZÍTETT ÁLLAPOT")
        print("=" * 70)
        print(json.dumps(prep_result, indent=2, default=str))
    elif SKIP_PREP and RUN_MODE != "build":
        _log("CPU előkészítési fázis átugorva (JAIDE_BENCH_SKIP_PREP=1); a meglévő állapot ellenőrzése")
        prep_result = inspect_prepared_state.remote(run_id)
        print("\n" + "=" * 70)
        print("MEGLÉVŐ ELŐKÉSZÍTETT ÁLLAPOT")
        print("=" * 70)
        print(json.dumps(prep_result, indent=2, default=str))
    else:
        _log("1. LÉPÉS: CPU előkészítés ellenőrzése / futtatása")
        prep_result = prepare_cpu.remote(run_id, build_only=RUN_MODE == "build")
        print("\n" + "=" * 70)
        print("CPU ELŐKÉSZÍTÉS EREDMÉNYE")
        print("=" * 70)
        print(json.dumps(prep_result, indent=2, default=str))

    if RUN_MODE != "prep" and not (
        prep_result.get("distributed_binary_present") and prep_result.get("inference_binary_present")
    ):
        print("\n" + "=" * 70)
        print("MEGSZAKÍTÁS: hiányzik a tanító- vagy inferenciabináris")
        print("=" * 70)
        raise RuntimeError("A tanító- vagy inferenciabináris nem áll rendelkezésre")

    dataset_ok = prep_result.get("phases", {}).get("C_prep_dataset", {}).get("sample_count", 0) > 0
    if RUN_MODE != "build" and not dataset_ok:
        print("\n" + "=" * 70)
        print("MEGSZAKÍTÁS: az adathalmaz nincs előkészítve")
        print("=" * 70)
        raise RuntimeError("Az adathalmaz nem áll készen a betanításhoz")

    if RUN_MODE in {"prep", "build"}:
        print("\n" + "=" * 70)
        if RUN_MODE == "build":
            print("GPU BINÁRIS BOOTSTRAP MODAL FUTÁS BEFEJEZŐDÖTT")
        else:
            print("KÜLÖN DATASET-ELŐKÉSZÍTŐ MODAL FUTÁS BEFEJEZŐDÖTT")
        print("=" * 70)
        print(json.dumps(prep_result, indent=2, default=str))
        return

    _log("2. LÉPÉS: GPU betanítás és inferencia indítása")
    gpu_result = run_gpu_train_and_infer.remote(run_id, prep_result)
    print("\n" + "=" * 70)
    print("GPU FÁZIS EREDMÉNYE")
    print("=" * 70)
    print(json.dumps(gpu_result, indent=2, default=str))
    if gpu_result.get("verified_success") is not True:
        raise RuntimeError("A GPU betanítás, telemetria vagy az inferencia ellenőrzése nem felelt meg az elvárásoknak")

    final = {
        "run_id": run_id,
        "cpu_phase": prep_result,
        "gpu_phase": gpu_result,
    }
    print("\n" + "=" * 70)
    print("VÉGSŐ EREDMÉNY")
    print("=" * 70)
    print(json.dumps(final, indent=2, default=str))

def cli() -> None:
    _validate_settings()
    if not (LOCAL_PROJECT_DIR / "build.zig").is_file():
        raise SystemExit("A jaide-bench parancsot a JAIDE repository gyökeréből futtasd")
    with modal.enable_output(), app.run():
        main()


if __name__ == "__main__":
    cli()
