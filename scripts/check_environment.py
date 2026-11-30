"""Write machine/runtime information and verify an explicitly selected device."""
import argparse
from common import add_device_args, configure, environment, run_cli, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_device_args(p)
    p.add_argument("--output", default="results/environment.json")
    args = p.parse_args()
    # Save an environment report even if GPU initialization fails.
    error = None
    try:
        configure(args.device, args.threads)
    except RuntimeError as exc:
        error = str(exc)
    info = environment(args.device)
    info["device_check_error"] = error
    write_json(args.output, info)
    for key in ("cpu_model", "architecture", "environment", "threads", "device",
                "gpu_model", "cuda_available", "mps_available", "memory_available_bytes"):
        print(f"{key}: {info[key]}")
    print(f"Report: {args.output}")
    if error:
        raise RuntimeError(error)


if __name__ == "__main__":
    run_cli(main)
