#!/usr/bin/env python3
"""Download a Hugging Face model snapshot into the default HF cache.

Respects HF_HOME/HF_TOKEN from the environment — set those (or bind a
persistent dir over /model/hf-cache, per vllm.def) rather than passing
a cache path here, so this script and `vllm serve` always agree on
where the weights live.
"""
import argparse

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        nargs="?",
        default="Qwen/Qwen3.5-9B-Instruct",
        help="Hugging Face repo id to download (default: %(default)s)",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Specific revision/branch/tag/commit (default: latest)",
    )
    args = parser.parse_args()

    path = snapshot_download(repo_id=args.model, revision=args.revision)
    print(f"Downloaded '{args.model}' to: {path}")


if __name__ == "__main__":
    main()
