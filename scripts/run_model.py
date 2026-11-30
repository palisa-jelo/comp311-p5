"""Try a short local text-generation demo (early stopping is allowed here)."""
import argparse
from common import PROMPT, add_device_args, configure, positive_int, run_cli
from model_utils import load_model, prompt_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_device_args(p)
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--max-new-tokens", type=positive_int, default=32)
    args = p.parse_args()
    if args.max_new_tokens > 256:
        p.error("pilot output is capped at 256 new tokens")
    import torch
    configure(args.device, args.threads)
    model, tokenizer, load_seconds = load_model(args.device)
    inputs = prompt_inputs(tokenizer, 1, args.prompt).to(args.device)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                use_cache=True, pad_token_id=tokenizer.eos_token_id)
    print(f"Model load: {load_seconds:.2f} s; device: {args.device}")
    print(tokenizer.decode(output[0, inputs['input_ids'].shape[1]:].cpu(), skip_special_tokens=True))


if __name__ == "__main__":
    run_cli(main)
