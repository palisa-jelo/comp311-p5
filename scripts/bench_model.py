"""Fixed-work greedy inference: batch completion, throughput, and separate TTFT."""
import argparse
import statistics
from common import (MODEL_ID, MODEL_REVISION, PROMPT, add_device_args, configure,
                    measured, positive_int, run_cli, save_results, summary)
from model_utils import first_token, generate_fixed, load_model, prompt_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_device_args(p)
    p.add_argument("--batch-sizes", nargs="+", type=positive_int, default=[1, 4])
    p.add_argument("--new-tokens", type=positive_int, default=32)
    p.add_argument("--trials", type=positive_int, default=3)
    p.add_argument("--warmup", type=positive_int, default=1)
    p.add_argument("--output", default="results/model-cpu.csv")
    args = p.parse_args()
    if max(args.batch_sizes) > 16 or args.new_tokens > 256:
        p.error("pilot limits: batch size <= 16 and new tokens <= 256")
    import torch
    configure(args.device, args.threads)
    model, tokenizer, load_seconds = load_model(args.device)
    print(f"Loaded FP32 model on {args.device} in {load_seconds:.2f} s", flush=True)
    raw, summaries, prompts = [], [], {}
    with torch.inference_mode():
        for batch in args.batch_sizes:
            inputs = prompt_inputs(tokenizer, batch)
            prompts[str(batch)] = inputs["input_ids"][0].tolist()
            operation = lambda: generate_fixed(model, inputs, args.device, args.new_tokens)
            for _ in range(args.warmup):
                measured(operation, args.device)
            values = []
            for trial in range(1, args.trials + 1):
                seconds, output = measured(operation, args.device)
                if tuple(output.shape) != (batch, args.new_tokens):
                    raise RuntimeError("Unexpected generated-token count; timing is not comparable.")
                count = output.numel()
                values.append(seconds)
                raw.append({"device": args.device, "batch_size": batch, "metric": "completion",
                            "trial": trial, "seconds": seconds, "generated_tokens": count,
                            "generated_token_ids": output.tolist()})
                print(f"batch={batch}, trial={trial}: {seconds:.3f} s, {count / seconds:.1f} tokens/s", flush=True)
            ttft = []
            if batch == 1:
                # Same decoder prefix, separate trials. Full throughput trials do NOT copy each token.
                measured(lambda: first_token(model, inputs, args.device), args.device)
                for trial in range(1, args.trials + 1):
                    seconds, token = measured(lambda: first_token(model, inputs, args.device), args.device)
                    ttft.append(seconds)
                    raw.append({"device": args.device, "batch_size": batch, "metric": "first_token",
                                "trial": trial, "seconds": seconds, "generated_tokens": 1,
                                "generated_token_ids": token.tolist()})
            median = statistics.median(values)
            summaries.append({"device": args.device, "batch_size": batch,
                              "prompt_tokens_per_sequence": inputs["input_ids"].shape[1],
                              "new_tokens_per_sequence": args.new_tokens,
                              "generated_tokens_per_batch": batch * args.new_tokens,
                              **summary(values), "requests_per_second": batch / median,
                              "tokens_per_second": batch * args.new_tokens / median,
                              "median_ttft_ms": statistics.median(ttft) * 1000 if ttft else "",
                              "model_load_seconds": load_seconds, "trials": args.trials})
    save_results(args.output, summaries, raw, args, {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "prompt": PROMPT,
        "prompt_token_ids": prompts, "attention": "eager", "use_cache": True,
        "generation": "custom greedy loop; exactly N tokens including any EOS; no sampling",
        "model_load_boundary": "cached safetensors -> FP32 model ready on target device; excludes tokenizer and download; not necessarily a cold filesystem cache",
        "request_boundary": "CPU token IDs -> CPU generated IDs; includes transfers, prefill, decoding, allocations, and completion wait",
        "ttft_boundary": "same decoder prefix as full request; first ID on CPU; separate batch-1 trials",
    })


if __name__ == "__main__":
    run_cli(main)
