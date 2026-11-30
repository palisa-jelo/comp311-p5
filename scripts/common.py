"""Shared device policy, provenance, and result writing for the lab pilot."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
import uuid

ROOT = Path(__file__).resolve().parents[1]
# Cache only public course model files, inside the starter (survives container rebuilds).
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROMPT = "Explain a CPU to a beginner in one sentence."
SEED = 311


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def add_device_args(parser):
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=positive_int, default=None,
                        help="CPU intra-op threads; default min(4, effective CPU count)")


def quota_count():
    """Read cgroup v2 or v1 CPU quota, when present."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def default_threads():
    counts = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        counts.append(len(os.sched_getaffinity(0)))
    if quota_count() is not None:
        counts.append(max(1, math.floor(quota_count())))
    return min(4, *counts)


def sync(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def configure(device, threads=None):
    import torch
    if device == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK; CPU fallback would invalidate the GPU benchmark.")
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable. Use native ARM64 Python on an Apple Silicon Mac; otherwise use CPU/reference results.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA host driver and CUDA container GPU access; otherwise use CPU/reference results.")
    torch.set_num_threads(threads or default_threads())
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        # A smoke operation catches unsupported GPU architectures/driver errors too.
        torch.ones(1, device=device).add_(1)
    elif device == "mps":
        torch.ones(1, device=device).add_(1)
    sync(device)


def command_output(command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL,
                                       timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment(device):
    import psutil
    import torch
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    limits = {}
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limits[name] = Path(name).read_text().strip()
        except OSError:
            pass
    gpu = None
    if device == "cuda" and torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    elif device == "mps" and torch.backends.mps.is_available():
        gpu = cpu + " integrated GPU (unified memory)"
    packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                if d.metadata["Name"]}
    # Hash the actual starter sources even when distributed as a zip without Git.
    source_hashes = {}
    for pattern in ("scripts/*.py", "requirements*.txt", ".devcontainer/*/devcontainer.json", ".devcontainer/Dockerfile"):
        for p in sorted(ROOT.glob(pattern)):
            source_hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "os": platform.platform(), "architecture": platform.machine(),
        "environment": "container" if Path("/.dockerenv").exists() else "native",
        "cpu_model": cpu, "logical_cpus": os.cpu_count(), "cpu_quota": quota_count(),
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "memory_total_bytes": psutil.virtual_memory().total,
        "memory_available_bytes": psutil.virtual_memory().available,
        "container_memory_limits": limits,
        "device": device, "gpu_model": gpu,
        "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
        "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
        "mps_cpu_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "dtype": "float32", "tf32": False, "seed": SEED,
        "packages": dict(sorted(packages.items())), "source_sha256": source_hashes,
        "git_commit": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
    }


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_results(output, summaries, raw, args, extra=None):
    output = Path(output)
    run_id = str(uuid.uuid4())
    for row in summaries + raw:
        row["run_id"] = run_id
    metadata = environment(args.device)
    metadata.update({"run_id": run_id, "arguments": vars(args), "command": sys.argv})
    metadata.update(extra or {})
    write_csv(output, summaries)
    write_csv(output.with_suffix(".raw.csv"), raw)
    write_json(output.with_suffix(".metadata.json"), metadata)
    print(f"Saved {output}, {output.with_suffix('.raw.csv')}, and {output.with_suffix('.metadata.json')}")


def summary(values):
    return {"median_seconds": statistics.median(values), "min_seconds": min(values),
            "max_seconds": max(values)}


def measured(function, device):
    sync(device)
    start = time.perf_counter()
    result = function()
    sync(device)
    return time.perf_counter() - start, result


def run_cli(main):
    try:
        main()
    except (RuntimeError, OSError, ValueError, ImportError) as exc:
        print(f"\nLab 5 error: {exc}\nNo automatic device fallback was performed. Save this error for the TA pilot report.", file=sys.stderr)
        raise SystemExit(1)
