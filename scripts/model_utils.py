"""Offline model loading and a deliberately simple, fixed-work greedy decoder."""
from pathlib import Path
import time
from common import MODEL_ID, MODEL_REVISION, PROMPT, sync


def snapshot_path():
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    except OSError as exc:
        raise RuntimeError("Model is not cached. Run python scripts/fetch_model.py once with internet access.") from exc
    if not (Path(path) / "model.safetensors").exists():
        raise RuntimeError("Model download is incomplete. Run python scripts/fetch_model.py again.")
    return path


def load_model(device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = snapshot_path()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    sync(device)
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager",
    ).to(device).eval()
    sync(device)
    load_seconds = time.perf_counter() - start
    return model, tokenizer, load_seconds


def prompt_inputs(tokenizer, batch_size, prompt=PROMPT):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tokenizer([text] * batch_size, return_tensors="pt", return_token_type_ids=False)


def token_stream(model, cpu_inputs, device):
    """Same prefix of work for TTFT and full generation. No per-token CPU copies."""
    import torch
    input_ids = cpu_inputs["input_ids"].to(device)
    mask = cpu_inputs["attention_mask"].to(device)
    cache = None
    while True:
        output = model(input_ids=input_ids, attention_mask=mask,
                       past_key_values=cache, use_cache=True, return_dict=True)
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cache = output.past_key_values
        del output
        yield next_token
        input_ids = next_token
        mask = torch.cat((mask, torch.ones_like(next_token)), dim=1)


def generate_fixed(model, cpu_inputs, device, new_tokens):
    """Ignore EOS in this benchmark: each sequence does exactly the requested work."""
    import torch
    stream = token_stream(model, cpu_inputs, device)
    try:
        tokens = [next(stream) for _ in range(new_tokens)]
        return torch.cat(tokens, dim=1).cpu()
    finally:
        stream.close()


def first_token(model, cpu_inputs, device):
    stream = token_stream(model, cpu_inputs, device)
    try:
        return next(stream).cpu()
    finally:
        stream.close()
