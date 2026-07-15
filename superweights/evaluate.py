"""Evaluation: perplexity, a lightweight zero-shot suite, generation demos
and the stop-word probability analysis from Yu et al. (2024).

The zero-shot suite implements standard multiple-choice log-likelihood
scoring (like lm-eval-harness) with plain `datasets` + `torch`, so it runs on
Colab without extra dependencies. Absolute numbers can differ slightly from
lm-eval (prompt formatting), but all comparisons in this repo are
before/after comparisons under an identical harness, which is what matters.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .model_utils import model_device

# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------


def load_wikitext(split: str = "test") -> str:
    """WikiText-2 (raw) as one long string. splits: train / validation / test."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return "\n\n".join(t for t in ds["text"] if t.strip())


# ---------------------------------------------------------------------------
# Perplexity (sliding window, standard protocol)
# ---------------------------------------------------------------------------


@torch.no_grad()
def perplexity(
    model,
    tokenizer,
    text: Optional[str] = None,
    max_length: int = 2048,
    stride: int = 1024,
    max_tokens: Optional[int] = 200_000,
    progress: bool = True,
) -> float:
    """Sliding-window perplexity; ``text=None`` loads WikiText-2 test."""
    if text is None:
        text = load_wikitext("test")
    enc = tokenizer(text, return_tensors="pt").input_ids
    if max_tokens is not None:
        enc = enc[:, :max_tokens]
    n = enc.shape[1]
    device = model_device(model)
    max_length = min(max_length, getattr(model.config, "max_position_embeddings", max_length))

    nll_sum, token_count = 0.0, 0
    prev_end = 0
    starts = range(0, n, stride)
    for begin in tqdm(starts, disable=not progress, desc="perplexity", leave=False):
        end = min(begin + max_length, n)
        target_len = end - prev_end  # only score tokens not scored before
        input_ids = enc[:, begin:end].to(device)
        labels = input_ids.clone()
        labels[:, :-target_len] = -100
        out = model(input_ids, labels=labels)
        # out.loss is the mean over (target_len - 1 or target_len) label tokens;
        # count the actual number of scored positions for an exact aggregate.
        valid = (labels[:, 1:] != -100).sum().item()
        nll_sum += out.loss.float().item() * valid
        token_count += valid
        prev_end = end
        if end == n:
            break
    return math.exp(nll_sum / max(token_count, 1))


# ---------------------------------------------------------------------------
# Generation demo
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 60,
    do_sample: bool = False,
    temperature: float = 0.8,
    seed: Optional[int] = 0,
) -> str:
    if seed is not None and do_sample:
        torch.manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(model_device(model))
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=0.95 if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Zero-shot multiple-choice suite
# ---------------------------------------------------------------------------


@dataclass
class MCExample:
    context: str          # shared prefix ("Question: ...\nAnswer:")
    choices: List[str]    # continuations, each usually starting with a space
    answer: int           # index of the correct choice


RANDOM_BASELINES = {
    "arc_easy": 0.25,
    "arc_challenge": 0.25,
    "hellaswag": 0.25,
    "sciq": 0.25,
    "piqa": 0.5,
    "winogrande": 0.5,
}

DEFAULT_TASKS = ("arc_easy", "hellaswag", "sciq")


def _load_arc(config: str, limit: int, seed: int) -> List[MCExample]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", config, split="test")
    ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    examples = []
    for ex in ds:
        labels = ex["choices"]["label"]
        if ex["answerKey"] not in labels:
            continue
        examples.append(
            MCExample(
                context=f"Question: {ex['question']}\nAnswer:",
                choices=[f" {t}" for t in ex["choices"]["text"]],
                answer=labels.index(ex["answerKey"]),
            )
        )
    return examples


def _load_hellaswag(limit: int, seed: int) -> List[MCExample]:
    from datasets import load_dataset

    ds = load_dataset("Rowan/hellaswag", split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))

    def clean(s: str) -> str:
        return s.replace(" [title]", ". ").replace("[header] ", "").strip()

    return [
        MCExample(
            context=clean(f"{ex['activity_label']}: {ex['ctx']}"),
            choices=[f" {clean(e)}" for e in ex["endings"]],
            answer=int(ex["label"]),
        )
        for ex in ds
    ]


def _load_sciq(limit: int, seed: int) -> List[MCExample]:
    from datasets import load_dataset

    ds = load_dataset("allenai/sciq", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    examples = []
    for ex in ds:
        support = (ex.get("support") or "").strip()
        prefix = f"{support}\n" if support else ""
        examples.append(
            MCExample(
                context=f"{prefix}Question: {ex['question']}\nAnswer:",
                choices=[
                    f" {ex['correct_answer']}",
                    f" {ex['distractor1']}",
                    f" {ex['distractor2']}",
                    f" {ex['distractor3']}",
                ],
                answer=0,
            )
        )
    return examples


def _load_piqa(limit: int, seed: int) -> List[MCExample]:
    from datasets import load_dataset

    ds = load_dataset("ybisk/piqa", split="validation", trust_remote_code=True)
    ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    return [
        MCExample(
            context=f"Question: {ex['goal']}\nAnswer:",
            choices=[f" {ex['sol1']}", f" {ex['sol2']}"],
            answer=int(ex["label"]),
        )
        for ex in ds
    ]


def _load_winogrande(limit: int, seed: int) -> List[MCExample]:
    from datasets import load_dataset

    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation",
                      trust_remote_code=True)
    ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    examples = []
    for ex in ds:
        sentence = ex["sentence"]
        cut = sentence.index("_")
        tail = sentence[cut + 1:]
        examples.append(
            MCExample(
                # context differs per choice -> encode the choice into the
                # "choices" and share no prefix; the common tail is scored.
                context="",
                choices=[
                    sentence[:cut] + ex["option1"] + tail,
                    sentence[:cut] + ex["option2"] + tail,
                ],
                answer=int(ex["answer"]) - 1,
            )
        )
    return examples


TASK_LOADERS: Dict[str, Callable[[int, int], List[MCExample]]] = {
    "arc_easy": lambda limit, seed: _load_arc("ARC-Easy", limit, seed),
    "arc_challenge": lambda limit, seed: _load_arc("ARC-Challenge", limit, seed),
    "hellaswag": _load_hellaswag,
    "sciq": _load_sciq,
    "piqa": _load_piqa,
    "winogrande": _load_winogrande,
}


@torch.no_grad()
def _score_example(model, tokenizer, ex: MCExample, device) -> Dict[str, int]:
    """Log-likelihood of each choice given the context (one forward pass for
    all choices, right-padded — scored positions never attend to padding)."""
    ctx_len = len(tokenizer(ex.context).input_ids) if ex.context else 1
    seqs = [tokenizer(ex.context + choice).input_ids for choice in ex.choices]
    max_len = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s)
        attn[i, : len(s)] = 1
    logits = model(input_ids.to(device), attention_mask=attn.to(device)).logits.float()
    logprobs = F.log_softmax(logits, dim=-1)

    scores, scores_norm = [], []
    for i, (s, choice) in enumerate(zip(seqs, ex.choices)):
        n_ctx = min(ctx_len, len(s) - 1)  # ensure at least one scored token
        # tokens s[n_ctx:] are predicted by positions n_ctx-1 .. len(s)-2
        tgt = torch.tensor(s[n_ctx:], device=device)
        lp = logprobs[i, n_ctx - 1 : len(s) - 1].gather(1, tgt.unsqueeze(1)).sum()
        scores.append(float(lp))
        scores_norm.append(float(lp) / max(len(choice), 1))
    return {
        "pred": int(torch.tensor(scores).argmax()),
        "pred_norm": int(torch.tensor(scores_norm).argmax()),
    }


@torch.no_grad()
def score_task(
    model,
    tokenizer,
    examples: Sequence[MCExample],
    progress: bool = True,
    desc: str = "task",
) -> Dict[str, float]:
    device = model_device(model)
    correct = correct_norm = 0
    for ex in tqdm(examples, disable=not progress, desc=desc, leave=False):
        picks = _score_example(model, tokenizer, ex, device)
        correct += picks["pred"] == ex.answer
        correct_norm += picks["pred_norm"] == ex.answer
    n = len(examples)
    random_acc = sum(1.0 / len(ex.choices) for ex in examples) / max(n, 1)
    return {
        "acc": correct / max(n, 1),
        "acc_norm": correct_norm / max(n, 1),
        "n": n,
        "random": random_acc,
    }


def load_tasks(
    tasks: Sequence[str] = DEFAULT_TASKS,
    limit: int = 200,
    seed: int = 1234,
    verbose: bool = True,
) -> Dict[str, List[MCExample]]:
    """Download/prepare task examples once; reuse across many evaluations."""
    loaded: Dict[str, List[MCExample]] = {}
    for task in tasks:
        try:
            loaded[task] = TASK_LOADERS[task](limit, seed)
        except Exception as e:  # e.g. dataset script removed in datasets>=3
            if verbose:
                print(f"[zero-shot] skipping task {task!r}: {type(e).__name__}: {e}")
    if not loaded:
        raise RuntimeError("No zero-shot task could be loaded.")
    return loaded


def zero_shot_suite(
    model,
    tokenizer,
    tasks: Sequence[str] = DEFAULT_TASKS,
    limit: int = 200,
    seed: int = 1234,
    examples: Optional[Dict[str, List[MCExample]]] = None,
    progress: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Evaluate several multiple-choice tasks; adds a 'macro_avg' entry.

    Pass ``examples`` (from :func:`load_tasks`) to avoid re-downloading and to
    guarantee identical examples across before/after comparisons.
    """
    if examples is None:
        examples = load_tasks(tasks, limit=limit, seed=seed, verbose=progress)
    results: Dict[str, Dict[str, float]] = {}
    for task, exs in examples.items():
        results[task] = score_task(model, tokenizer, exs, progress=progress, desc=task)
    accs = [r["acc"] for r in results.values()]
    accs_norm = [r["acc_norm"] for r in results.values()]
    rands = [r["random"] for r in results.values()]
    results["macro_avg"] = {
        "acc": sum(accs) / len(accs),
        "acc_norm": sum(accs_norm) / len(accs_norm),
        "n": sum(r["n"] for r in results.values() if "n" in r),
        "random": sum(rands) / len(rands),
    }
    return results


def format_suite(results: Dict[str, Dict[str, float]]) -> str:
    lines = [f"{'task':<14} {'acc':>7} {'acc_norm':>9} {'random':>7}"]
    for task, r in results.items():
        lines.append(
            f"{task:<14} {r['acc']:>7.3f} {r['acc_norm']:>9.3f} {r['random']:>7.3f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stop-word probability mass (Yu et al. Fig. 6: removing the super weight
# shifts next-token probability mass onto stop words)
# ---------------------------------------------------------------------------

DEFAULT_STOPWORDS = (
    "the", "a", "an", "of", "to", "and", "in", "is", "was", "it",
    ",", ".", "\n", "'", '"', "-", "that", "on", "for", "as",
)


@torch.no_grad()
def stopword_mass(
    model,
    tokenizer,
    text: Optional[str] = None,
    stopwords: Sequence[str] = DEFAULT_STOPWORDS,
    max_tokens: int = 512,
) -> float:
    """Average next-token probability mass assigned to stop-word tokens."""
    from .model_utils import default_detection_text

    text = text if text is not None else default_detection_text()
    ids: set = set()
    for w in stopwords:
        for variant in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
    idx = torch.tensor(sorted(ids))

    input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens]
    input_ids = input_ids.to(model_device(model))
    probs = F.softmax(model(input_ids).logits[0].float(), dim=-1)
    return float(probs[:, idx].sum(dim=-1).mean())
