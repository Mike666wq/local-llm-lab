#!/usr/bin/env python3
"""Download the Golden-Qwen4-35B-A3B-8GB GGUF and its engram sidecar.

Total ~31 GB (20.3 GB model + 10.7 GB engram).

Usage:
    python download_model.py                    # to ./Golden-Qwen4-8GB
    python download_model.py --dir D:/models/qwen4
    python download_model.py --no-engram        # model only (~20.3 GB)
"""
import argparse
import os
import sys

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("Install first:  pip install huggingface_hub", file=sys.stderr)
    sys.exit(1)

# (repo_id, filename, revision, human label)
FILES = [
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF",
     "Golden-Qwen4-35B-A3B-8GB-Q4.gguf",
     None,
     "main model  (20.3 GiB)"),
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF",
     "draft_vocab_world_88k.bin",
     None,
     "MTP draft vocab  (378 KiB)"),
    ("unsloth/Qwen4-35B-A3B-GGUF",
     "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
     "9bf175881f7277a5721b020e78d42b0983b07cb1",
     "engram sidecar  (10.7 GiB, REQUIRED)"),
]

# non-essential but useful
EXTRAS = [
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "run_golden_qwen4_8gb_windows.ps1", None),
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "build_slender_cuda12.sh", None),
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "SHA256SUMS.txt", None),
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "README.md", None),
]


def human(n):
    return f"{n / 2**30:.2f} GiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./Golden-Qwen4-8GB", help="target directory")
    ap.add_argument("--no-engram", action="store_true",
                    help="skip the 10.7 GiB engram sidecar (model will not run)")
    ap.add_argument("--no-extras", action="store_true",
                    help="skip launcher scripts and checksums")
    args = ap.parse_args()

    os.makedirs(args.dir, exist_ok=True)
    print(f"target: {os.path.abspath(args.dir)}\n")

    total = 0
    for repo, fn, rev, label in FILES:
        if args.no_engram and "engram" in fn:
            print(f"SKIP  {label}")
            continue
        print(f"GET   {label}")
        print(f"      {repo}/{fn}")
        p = hf_hub_download(repo_id=repo, filename=fn, revision=rev,
                            local_dir=args.dir)
        size = os.path.getsize(p)
        total += size
        print(f"      -> {p}  ({human(size)})\n")

    if not args.no_extras:
        print("--- extras ---")
        for repo, fn, rev in EXTRAS:
            try:
                p = hf_hub_download(repo_id=repo, filename=fn, revision=rev,
                                    local_dir=args.dir)
                print(f"OK  {fn}")
            except Exception as e:
                print(f"SKIP {fn}: {e}")

    print(f"\ndone. downloaded {human(total)} in this run")
    print("\nverify integrity:")
    print(f"  cd {args.dir} && sha256sum --ignore-missing -c SHA256SUMS.txt")


if __name__ == "__main__":
    main()
