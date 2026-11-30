"""Download the pinned public model once; benchmark scripts then run offline."""
import argparse
from pathlib import Path
import time
from common import MODEL_ID, MODEL_REVISION, run_cli


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from huggingface_hub import snapshot_download
    print(f"Downloading {MODEL_ID}\nRevision: {MODEL_REVISION}", flush=True)
    start = time.perf_counter()
    path = Path(snapshot_download(
        MODEL_ID, revision=MODEL_REVISION,
        allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                        "vocab.json", "merges.txt", "README.md"],
    ))
    size = sum(p.stat().st_size for p in path.iterdir() if p.is_file())
    print(f"Cached snapshot: {path}\nSelected snapshot size: {size / 1024**2:.1f} MiB")
    print(f"Fetch/check time: {time.perf_counter() - start:.1f} s (not inference time)")


if __name__ == "__main__":
    run_cli(main)
