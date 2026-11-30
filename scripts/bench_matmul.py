"""Measure FP32 matrix multiplication with resident-data and CPU-to-CPU boundaries."""
import argparse
import math
import time
from common import (SEED, add_device_args, configure, positive_int, run_cli,
                    save_results, summary, sync)


def time_group(operation, device, iterations):
    sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        result = operation()
        # Each operation completes before the next: this is latency, not queued throughput.
        sync(device)
        del result
    return (time.perf_counter() - start) / iterations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_device_args(p)
    p.add_argument("--sizes", nargs="+", type=positive_int, default=[64, 256, 1024])
    p.add_argument("--trials", type=positive_int, default=5)
    p.add_argument("--warmup", type=positive_int, default=3)
    p.add_argument("--output", default="results/matmul-cpu.csv")
    args = p.parse_args()
    if max(args.sizes) > 4096:
        p.error("pilot sizes are capped at 4096 to limit memory use")
    import torch
    configure(args.device, args.threads)
    raw, summaries = [], []
    with torch.inference_mode():
        for n in args.sizes:
            gen = torch.Generator().manual_seed(SEED + n)
            a = torch.randn(n, n, generator=gen) / math.sqrt(n)
            b = torch.randn(n, n, generator=gen)
            # Independent higher-precision CPU reference; never part of the timer.
            expected = (a.double() @ b.double()).float()
            ad, bd = a.to(args.device), b.to(args.device)
            actual = (ad @ bd).cpu()
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            max_error = (actual - expected).abs().max().item()
            def resident():
                return ad @ bd
            def complete():
                return (a.to(args.device) @ b.to(args.device)).cpu()
            for boundary, operation in (("resident", resident), ("complete", complete)):
                for _ in range(args.warmup):
                    operation()
                    sync(args.device)
                estimate = time_group(operation, args.device, 1)
                iterations = min(1000, max(1, math.ceil(0.05 / max(estimate, 1e-9))))
                values = []
                for trial in range(1, args.trials + 1):
                    seconds = time_group(operation, args.device, iterations)
                    values.append(seconds)
                    raw.append({"device": args.device, "size": n, "boundary": boundary,
                                "trial": trial, "iterations": iterations,
                                "seconds_per_operation": seconds})
                row = {"device": args.device, "size": n, "boundary": boundary,
                       **summary(values), "median_ms": summary(values)["median_seconds"] * 1000,
                       "trials": args.trials, "iterations": iterations,
                       "max_absolute_error": max_error}
                summaries.append(row)
                print(f"{args.device:4} {n:4} {boundary:8}: {row['median_ms']:.4f} ms", flush=True)
    save_results(args.output, summaries, raw, args, {
        "correctness_tolerance": {"rtol": 1e-4, "atol": 1e-4},
        "timing": "FP32; per-operation completion wait; allocation included; input generation excluded; complete includes CPU/device copies",
    })


if __name__ == "__main__":
    run_cli(main)
