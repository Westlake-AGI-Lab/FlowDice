"""Filter exact DrawBench prompt matches out of Pick-a-Pic training prompts.

Usage:
    python scripts/prepare_pickapic_prompts.py \
        --input /path/to/pickscore_train.txt \
        --drawbench dataset/drawbench/test.txt \
        --output dataset/pickscore-train-no-drawbench.txt
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True, help="Raw Pick-a-Pic training prompts (one per line).")
    p.add_argument("--drawbench", type=Path, default=Path("dataset/drawbench/test.txt"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    drawbench = {line.strip() for line in args.drawbench.read_text(encoding="utf-8").splitlines() if line.strip()}
    kept: list[str] = []
    removed = 0
    for line in args.input.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s in drawbench:
            removed += 1
            continue
        kept.append(s)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(kept) + "\n"
    args.output.write_text(payload, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"Wrote {len(kept)} prompts to {args.output} (removed {removed} DrawBench matches, sha256={sha})")


if __name__ == "__main__":
    main()
