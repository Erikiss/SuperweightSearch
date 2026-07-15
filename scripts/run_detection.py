#!/usr/bin/env python
"""Detect super weights in a Hugging Face causal LM.

Example:
    python scripts/run_detection.py --model allenai/OLMo-1B-0724-hf --json out.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from superweights import detect_super_weights, known, load_model, model_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--max-iterations", type=int, default=10)
    ap.add_argument("--min-spike", type=float, default=50.0)
    ap.add_argument("--stop-ratio", type=float, default=0.2)
    ap.add_argument("--text", default=None, help="detection prompt (default: built-in)")
    ap.add_argument("--json", default=None, help="write detected coordinates to this file")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model, trust_remote_code=args.trust_remote_code)
    print(model_summary(model))

    sws, report = detect_super_weights(
        model,
        tokenizer,
        text=args.text,
        max_iterations=args.max_iterations,
        min_spike=args.min_spike,
        stop_ratio=args.stop_ratio,
    )
    print(f"\n{len(sws)} super weight(s) found:")
    for sw in sws:
        print(f"  {sw}")
    print("\nComparison with reference coordinates (Yu et al. 2024):")
    print(known.compare(args.model, sws))

    if args.json:
        Path(args.json).write_text(json.dumps([sw.to_dict() for sw in sws], indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
