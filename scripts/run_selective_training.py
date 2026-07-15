#!/usr/bin/env python
"""Selective-training experiment (arXiv:2607.08733) from the command line.

Trains (a) super-weight coordinates, (b) local neighborhoods, (c) random
coordinates in the same layers, (d) LoRA — then evaluates zero-shot accuracy
after each arm and restores the model in between.

Example:
    python scripts/run_selective_training.py --model allenai/OLMo-1B-0724-hf \
        --budgets 100 1024 8192 --steps 200 --json results.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from superweights import (
    LoRAInjector,
    SelectiveTrainer,
    detect_super_weights,
    load_model,
    load_wikitext,
    make_lm_batches,
    model_summary,
    neighborhood_coordinates,
    random_coordinates,
    super_weight_coordinates,
    zero_shot_suite,
)
from superweights.evaluate import load_tasks, format_suite
from superweights.training import ATTENTION_TARGETS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 1024, 8192])
    ap.add_argument("--neighborhood-budget", type=int, default=36_864)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3, help="lr for coordinate arms")
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--eval-limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    print(model_summary(model))

    sws, report = detect_super_weights(model, tokenizer)
    if not sws:
        sys.exit("No super weights detected — nothing to train selectively.")
    sw_layers = sorted({sw.layer for sw in sws})
    extremes = report.first_pass()

    tasks = load_tasks(limit=args.eval_limit, seed=1234)
    batches = make_lm_batches(
        tokenizer, load_wikitext("train"), steps=args.steps,
        batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed,
    )

    def evaluate(tag):
        res = zero_shot_suite(model, tokenizer, examples=tasks)
        print(f"\n== {tag} ==\n{format_suite(res)}")
        return res

    results = {"model": args.model, "config": vars(args),
               "super_weights": [sw.to_dict() for sw in sws], "arms": []}
    baseline = evaluate("baseline (untrained)")
    results["baseline"] = baseline

    arms = []
    for b in args.budgets:
        arms.append(("superweight", super_weight_coordinates(model, sws, b, extremes=extremes)))
    arms.append(("neighborhood",
                 neighborhood_coordinates(model, sws, args.neighborhood_budget)))
    for i, b in enumerate(args.budgets):
        arms.append(("random", random_coordinates(
            model, sw_layers, b, seed=args.seed + i,
            exclude=[(sw.module, sw.row, sw.col) for sw in sws])))

    for strategy, cs in arms:
        print(f"\n### {strategy}: {cs.describe()}")
        trainer = SelectiveTrainer(model, cs)
        losses = trainer.train(batches, lr=args.lr,
                               gradient_checkpointing=args.gradient_checkpointing)
        off = trainer.verify_only_targets_changed()
        assert off == 0.0, f"off-target drift {off}"
        res = evaluate(f"{strategy} ({cs.total()} params)")
        results["arms"].append({
            "strategy": strategy, "n_trainable": cs.total(), "name": cs.name,
            "losses": losses, "suite": res, "moved": trainer.changed_summary(),
        })
        trainer.restore()

    for name, targets, lr in (
        ("lora_attention", ATTENTION_TARGETS, args.lr_lora),
        ("lora_down_proj", ("down_proj",), args.lr_lora),
    ):
        lora = LoRAInjector(model, target_suffixes=targets, rank=args.lora_rank).attach()
        print(f"\n### {name}: {lora.n_trainable} params "
              f"({lora.fraction_of_model():.4%} of model)")
        losses = lora.train(batches, lr=lr)
        res = evaluate(f"{name} ({lora.n_trainable} params)")
        results["arms"].append({
            "strategy": name, "n_trainable": lora.n_trainable,
            "losses": losses, "suite": res,
        })
        lora.remove()

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
