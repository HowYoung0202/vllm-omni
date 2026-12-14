#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Annotate one npu_mem_*.json with run provenance and write a receipt."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--peak", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-revision", default="")
    parser.add_argument("--task", required=True)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--images", required=True, type=int)
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    data = json.loads(args.memory.read_text(encoding="utf-8"))
    if not data:
        raise SystemExit(f"empty memory evidence: {args.memory}")

    meta = {
        "run_id": args.run_id,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_name": args.model_name,
        "model_revision": args.model_revision or None,
        "task": args.task,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "images": args.images,
        "n": args.n,
        "devices": [int(d) for d in args.devices.split(",")],
        "baseline_sha256": digest(args.baseline),
        "peak_sha256": digest(args.peak),
    }
    for value in data.values():
        value.update(meta)

    args.memory.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    receipt = args.memory.with_suffix(".receipt.json")
    receipt_data = dict(meta, label=args.label, npu_mem_sha256=digest(args.memory))
    receipt.write_text(json.dumps(receipt_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"memory receipt: {receipt}")


if __name__ == "__main__":
    main()
