"""Selective training — the core experiment of arXiv:2607.08733.

The paper's finding: fine-tuning ONLY the super-weight coordinates (budgets
from ~100 to 8,192 parameters) collapses OLMo-1B/7B to random-guessing
accuracy; growing the trainable set to local neighborhoods (up to ~36K
parameters) does not help. Training the SAME NUMBER of randomly chosen
coordinates in the SAME down_proj matrices improves over the baseline —
so the failure is about WHICH coordinates are trained, not about sparsity.
Vanilla LoRA (a structured low-rank update over whole matrices, ~0.16% of
parameters) succeeds, on attention weights as well as on down_proj.

Implementation notes
--------------------
* Only the selected coordinates are ever WRITTEN: we keep an fp32 "master"
  copy of just those entries and run AdamW on them (dense gradients are
  computed for the whole matrix, but updates touch only the selection).
  This also solves a bf16 pitfall: tiny updates to a bf16 weight can be
  smaller than the representable step and would silently vanish; the fp32
  master accumulates them correctly.
* ``verify_only_targets_changed()`` proves after training that every
  off-target entry is bit-identical to the snapshot.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
from tqdm.auto import tqdm

from .detect import SuperWeight, LayerExtremes
from .model_utils import get_down_proj_modules, get_module_by_name, model_device


# ---------------------------------------------------------------------------
# Coordinate sets
# ---------------------------------------------------------------------------


@dataclass
class CoordinateSet:
    """Named set of trainable coordinates: module name -> LongTensor [k, 2]
    of (row, col) index pairs into that module's weight matrix."""

    name: str
    coords: Dict[str, torch.Tensor] = field(default_factory=dict)

    def total(self) -> int:
        return sum(int(c.shape[0]) for c in self.coords.values())

    def as_tuples(self) -> List[Tuple[str, int, int]]:
        out = []
        for module, rc in self.coords.items():
            out.extend((module, int(r), int(c)) for r, c in rc.tolist())
        return out

    def describe(self) -> str:
        per = ", ".join(f"{m.split('.layers.')[-1]}: {c.shape[0]}" for m, c in self.coords.items())
        return f"{self.name}: {self.total()} coordinates ({per})"


def _dedupe(pairs: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    seen, out = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _to_tensor(pairs: Sequence[Tuple[int, int]]) -> torch.Tensor:
    if len(pairs) == 0:
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.tensor(list(pairs), dtype=torch.long)


def super_weight_coordinates(
    model: nn.Module,
    super_weights: Sequence[SuperWeight],
    budget: int,
    extremes: Optional[Dict[int, LayerExtremes]] = None,
    metric: str = "contribution",
    name: Optional[str] = None,
) -> CoordinateSet:
    """Top-``budget`` "super-weight-like" coordinates in the super-weight layers.

    The detected super weights themselves are always included; the rest of the
    budget is filled with the highest-ranked coordinates of the same
    down_proj matrices, ranked by

    * ``contribution`` (default): ``|W[i, j]| * max_t |X_j(t)|`` — the maximal
      contribution of the entry to the layer output, using the per-channel
      input maxima recorded during detection (pass ``report.first_pass()``).
    * ``weight``: plain magnitude ``|W[i, j]|``.

    The paper trains "Super Weights in isolation (100 to 8,192 parameters)";
    the exact expansion rule is not recoverable from the abstract, so this is
    the natural generalization of the detection criterion — both rules put
    the detected super weights at the very top of the ranking.
    """
    if metric == "contribution" and extremes is None:
        raise ValueError(
            "metric='contribution' needs `extremes` (use detect_super_weights()'s "
            "report.first_pass()), or choose metric='weight'."
        )
    by_module: Dict[str, List[SuperWeight]] = {}
    for sw in super_weights:
        by_module.setdefault(sw.module, []).append(sw)

    scored: List[Tuple[float, str, int, int]] = []
    for module_name, sws in by_module.items():
        module = get_module_by_name(model, module_name)
        w = module.weight.detach().float().abs()
        if metric == "contribution":
            layer = sws[0].layer
            in_max = extremes[layer].in_max.to(w.device)
            imp = w * in_max.unsqueeze(0)
        elif metric == "weight":
            imp = w
        else:
            raise ValueError(f"unknown metric {metric!r}")
        k = min(budget, imp.numel())
        vals, flat = torch.topk(imp.flatten(), k)
        rows = (flat // w.shape[1]).tolist()
        cols = (flat % w.shape[1]).tolist()
        scored.extend((float(v), module_name, r, c) for v, r, c in zip(vals.tolist(), rows, cols))

    scored.sort(key=lambda t: -t[0])
    picked: Dict[str, List[Tuple[int, int]]] = {m: [] for m in by_module}
    for sw in super_weights:  # always in, first
        if (sw.row, sw.col) not in picked[sw.module]:
            picked[sw.module].append((sw.row, sw.col))
    n = sum(len(v) for v in picked.values())
    for _, module_name, r, c in scored:
        if n >= budget:
            break
        if (r, c) not in picked[module_name]:
            picked[module_name].append((r, c))
            n += 1
    return CoordinateSet(
        name=name or f"superweight_top{budget}",
        coords={m: _to_tensor(v) for m, v in picked.items() if v},
    )


def neighborhood_coordinates(
    model: nn.Module,
    super_weights: Sequence[SuperWeight],
    budget: int,
    mode: str = "block",
    name: Optional[str] = None,
) -> CoordinateSet:
    """Local neighborhoods around each super weight (paper: up to ~36K params).

    * ``block``: square index block centered on (row, col), grown until the
      per-super-weight budget is filled (ordered by Chebyshev distance).
    * ``rowcol``: the full output row and input column through the super
      weight (trimmed to ``budget`` by |W| if needed).
    """
    per_budget = max(1, budget // max(len(super_weights), 1))
    coords: Dict[str, List[Tuple[int, int]]] = {}
    for sw in super_weights:
        module = get_module_by_name(model, sw.module)
        n_rows, n_cols = module.weight.shape
        pairs: List[Tuple[int, int]]
        if mode == "block":
            half = max(1, int(math.ceil(math.sqrt(per_budget))) // 2 + 1)
            grid = [
                (r, c)
                for r in range(max(0, sw.row - half), min(n_rows, sw.row + half + 1))
                for c in range(max(0, sw.col - half), min(n_cols, sw.col + half + 1))
            ]
            grid.sort(key=lambda rc: max(abs(rc[0] - sw.row), abs(rc[1] - sw.col)))
            pairs = grid[:per_budget]
        elif mode == "rowcol":
            pairs = [(sw.row, c) for c in range(n_cols)] + [
                (r, sw.col) for r in range(n_rows) if r != sw.row
            ]
            if len(pairs) > per_budget:
                w = module.weight.detach().float().abs()
                pairs.sort(key=lambda rc: -float(w[rc[0], rc[1]]))
                pairs = pairs[:per_budget]
                if (sw.row, sw.col) not in pairs:
                    pairs.insert(0, (sw.row, sw.col))
        else:
            raise ValueError(f"unknown mode {mode!r}")
        coords.setdefault(sw.module, []).extend(pairs)
    return CoordinateSet(
        name=name or f"neighborhood_{mode}_{budget}",
        coords={m: _to_tensor(_dedupe(v)) for m, v in coords.items()},
    )


def random_coordinates(
    model: nn.Module,
    layers: Sequence[int],
    count: int,
    seed: int = 0,
    exclude: Optional[Sequence[Tuple[str, int, int]]] = None,
    name: Optional[str] = None,
) -> CoordinateSet:
    """``count`` uniformly random coordinates inside the down_proj matrices of
    ``layers`` (the paper's control: same layers, same count, random spots)."""
    down = get_down_proj_modules(model)
    modules = [(down[l][0], down[l][1]) for l in layers]
    sizes = [m.weight.numel() for _, m in modules]
    total = sum(sizes)
    excluded = set(exclude or [])
    g = torch.Generator().manual_seed(seed)

    coords: Dict[str, List[Tuple[int, int]]] = {}
    n_drawn = 0
    # proportional split, remainder to the largest matrix
    quota = [int(round(count * s / total)) for s in sizes]
    quota[int(torch.tensor(sizes).argmax())] += count - sum(quota)
    for (module_name, module), q in zip(modules, quota):
        n_cols = module.weight.shape[1]
        chosen: List[Tuple[int, int]] = []
        while len(chosen) < q:
            flat = torch.randint(0, module.weight.numel(), (q * 2,), generator=g)
            for f in flat.tolist():
                r, c = f // n_cols, f % n_cols
                if (module_name, r, c) in excluded or (r, c) in chosen:
                    continue
                chosen.append((r, c))
                if len(chosen) >= q:
                    break
        coords[module_name] = chosen
        n_drawn += len(chosen)
    return CoordinateSet(
        name=name or f"random_{count}_seed{seed}",
        coords={m: _to_tensor(v) for m, v in coords.items()},
    )


# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------


def make_lm_batches(
    tokenizer,
    text: str,
    steps: int,
    batch_size: int = 4,
    seq_len: int = 512,
    seed: int = 0,
) -> List[Dict[str, torch.Tensor]]:
    """Chunk a corpus into ``steps`` causal-LM batches (input_ids == labels).

    Deterministic given the seed, so every experiment arm sees identical data.
    Batches are kept on CPU; the trainer moves them to the model device.
    """
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n_blocks = ids.shape[0] // seq_len
    if n_blocks < 1:
        raise ValueError("Training text shorter than one sequence.")
    blocks = ids[: n_blocks * seq_len].view(n_blocks, seq_len)
    order = torch.randperm(n_blocks, generator=torch.Generator().manual_seed(seed))
    batches = []
    need = steps * batch_size
    take = [order[i % n_blocks] for i in range(need)]
    for s in range(steps):
        chunk = torch.stack([blocks[i] for i in take[s * batch_size:(s + 1) * batch_size]])
        batches.append({"input_ids": chunk, "labels": chunk.clone()})
    return batches


# ---------------------------------------------------------------------------
# Sparse-coordinate AdamW + trainer
# ---------------------------------------------------------------------------


class _SparseAdamW:
    """AdamW that owns fp32 master values for a fixed coordinate selection of
    (possibly bf16) weight matrices and writes back only those entries."""

    def __init__(self, targets, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        # targets: list of (module, rows LongTensor, cols LongTensor) on device
        self.targets = targets
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.state = []
        for module, rows, cols in targets:
            master = module.weight.detach()[rows, cols].float().clone()
            self.state.append(
                {"master": master, "m": torch.zeros_like(master), "v": torch.zeros_like(master)}
            )
        self.t = 0

    @torch.no_grad()
    def step(self, max_grad_norm: Optional[float] = None):
        self.t += 1
        b1, b2 = self.betas
        grads = []
        for module, rows, cols in self.targets:
            if module.weight.grad is None:
                raise RuntimeError("No gradient on target module — did backward() run?")
            grads.append(module.weight.grad[rows, cols].float())
        if max_grad_norm is not None:
            norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
            if norm > max_grad_norm:
                grads = [g * (max_grad_norm / (norm + 1e-12)) for g in grads]
        for (module, rows, cols), st, g in zip(self.targets, self.state, grads):
            st["m"].mul_(b1).add_(g, alpha=1 - b1)
            st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
            m_hat = st["m"] / (1 - b1 ** self.t)
            v_hat = st["v"] / (1 - b2 ** self.t)
            if self.weight_decay:
                st["master"].mul_(1 - self.lr * self.weight_decay)
            st["master"].addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)
            module.weight.data[rows, cols] = st["master"].to(module.weight.dtype)

    def zero_grad(self):
        for module, _, _ in self.targets:
            module.weight.grad = None


class SelectiveTrainer:
    """Fine-tune ONLY the coordinates in a :class:`CoordinateSet`.

    Everything else is frozen; snapshots allow exact restore, and
    :meth:`verify_only_targets_changed` proves the isolation.
    """

    def __init__(self, model: nn.Module, coordinate_set: CoordinateSet,
                 snapshot_device: str = "cpu"):
        self.model = model
        self.coordinate_set = coordinate_set
        self._requires_grad_backup = {n: p.requires_grad for n, p in model.named_parameters()}
        for p in model.parameters():
            p.requires_grad_(False)

        self.targets = []
        self.snapshots: Dict[str, torch.Tensor] = {}
        for module_name, rc in coordinate_set.coords.items():
            module = get_module_by_name(model, module_name)
            module.weight.requires_grad_(True)
            device = module.weight.device
            self.targets.append((module, rc[:, 0].to(device), rc[:, 1].to(device)))
            self.snapshots[module_name] = module.weight.detach().to(snapshot_device).clone()
        self.losses: List[float] = []

    @property
    def n_trainable(self) -> int:
        return self.coordinate_set.total()

    def train(
        self,
        batches: Sequence[Dict[str, torch.Tensor]],
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        max_grad_norm: Optional[float] = 1.0,
        gradient_checkpointing: bool = False,
        progress: bool = True,
    ) -> List[float]:
        device = model_device(self.model)
        opt = _SparseAdamW(self.targets, lr=lr, weight_decay=weight_decay)
        was_training = self.model.training
        self.model.eval()  # decoder LMs here have no dropout; keep it deterministic
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        try:
            for batch in tqdm(batches, disable=not progress,
                              desc=f"train[{self.coordinate_set.name}]", leave=False):
                out = self.model(
                    input_ids=batch["input_ids"].to(device),
                    labels=batch["labels"].to(device),
                    use_cache=False,
                )
                opt.zero_grad()
                out.loss.backward()
                opt.step(max_grad_norm=max_grad_norm)
                self.losses.append(float(out.loss))
        finally:
            if gradient_checkpointing:
                self.model.gradient_checkpointing_disable()
            self.model.train(was_training)
        return self.losses

    @torch.no_grad()
    def verify_only_targets_changed(self) -> float:
        """Max |delta| over OFF-target entries (must be exactly 0.0)."""
        worst = 0.0
        for (module, rows, cols), (module_name, snap) in zip(
            self.targets, self.snapshots.items()
        ):
            delta = (module.weight.detach().float().cpu() - snap.float().cpu()).abs()
            delta[rows.cpu(), cols.cpu()] = 0.0
            worst = max(worst, float(delta.max()))
        return worst

    @torch.no_grad()
    def changed_summary(self) -> Dict[str, float]:
        """How far did the trained coordinates move?"""
        deltas = []
        for (module, rows, cols), (module_name, snap) in zip(
            self.targets, self.snapshots.items()
        ):
            before = snap[rows.cpu(), cols.cpu()].float()
            after = module.weight.detach()[rows, cols].float().cpu()
            deltas.append((after - before).abs())
        d = torch.cat(deltas)
        return {"mean_abs_delta": float(d.mean()), "max_abs_delta": float(d.max())}

    @torch.no_grad()
    def restore(self):
        """Write back the snapshots and the original requires_grad flags."""
        for module_name, snap in self.snapshots.items():
            module = get_module_by_name(self.model, module_name)
            module.weight.data.copy_(snap.to(module.weight.device, module.weight.dtype))
            module.weight.grad = None
        for n, p in self.model.named_parameters():
            p.requires_grad_(self._requires_grad_backup.get(n, True))


# ---------------------------------------------------------------------------
# Minimal LoRA (dependency-free, hook-based, cleanly removable)
# ---------------------------------------------------------------------------

ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRAInjector:
    """Attach rank-``r`` LoRA adapters to Linear modules matching the target
    suffixes. The paper's successful baseline: LoRA over attention matrices
    (~0.16% of parameters) — and the same low-rank update on down_proj.
    """

    def __init__(
        self,
        model: nn.Module,
        target_suffixes: Sequence[str] = ATTENTION_TARGETS,
        rank: int = 8,
        alpha: int = 16,
        layers: Optional[Sequence[int]] = None,
        seed: int = 0,
    ):
        self.model = model
        self.rank, self.alpha = rank, alpha
        self.scaling = alpha / rank
        self.adapters: List[Tuple[str, nn.Linear, nn.Parameter, nn.Parameter]] = []
        self._handles = []
        self._requires_grad_backup = {n: p.requires_grad for n, p in model.named_parameters()}

        g = torch.Generator().manual_seed(seed)
        import re

        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not any(name.endswith(f".{s}") or name.endswith(s) for s in target_suffixes):
                continue
            if layers is not None:
                m = re.search(r"(?:layers|h|blocks)\.(\d+)\.", name)
                if m is None or int(m.group(1)) not in layers:
                    continue
            device = module.weight.device
            a = torch.empty(rank, module.in_features)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            A = nn.Parameter(a.to(device=device, dtype=torch.float32))
            B = nn.Parameter(torch.zeros(module.out_features, rank,
                                         device=device, dtype=torch.float32))
            self.adapters.append((name, module, A, B))

        if not self.adapters:
            raise ValueError(f"No Linear modules matched {target_suffixes!r}.")

    def attach(self) -> "LoRAInjector":
        for p in self.model.parameters():
            p.requires_grad_(False)
        scaling = self.scaling

        for name, module, A, B in self.adapters:
            def hook(mod, args, output, A=A, B=B):
                x = args[0]
                delta = (x.to(A.dtype) @ A.t()) @ B.t()
                return output + (scaling * delta).to(output.dtype)

            self._handles.append(module.register_forward_hook(hook))
        return self

    def parameters(self) -> List[nn.Parameter]:
        return [p for _, _, A, B in self.adapters for p in (A, B)]

    @property
    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def fraction_of_model(self) -> float:
        return self.n_trainable / sum(p.numel() for p in self.model.parameters())

    def train(
        self,
        batches: Sequence[Dict[str, torch.Tensor]],
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        max_grad_norm: Optional[float] = 1.0,
        progress: bool = True,
    ) -> List[float]:
        if not self._handles:
            self.attach()
        device = model_device(self.model)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        losses = []
        was_training = self.model.training
        self.model.eval()
        try:
            for batch in tqdm(batches, disable=not progress, desc="train[lora]", leave=False):
                out = self.model(
                    input_ids=batch["input_ids"].to(device),
                    labels=batch["labels"].to(device),
                    use_cache=False,
                )
                opt.zero_grad()
                out.loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                opt.step()
                losses.append(float(out.loss))
        finally:
            self.model.train(was_training)
        self.losses = losses
        return losses

    def remove(self):
        """Detach all adapters — the base model is untouched by construction."""
        for h in self._handles:
            h.remove()
        self._handles = []
        for n, p in self.model.named_parameters():
            p.requires_grad_(self._requires_grad_backup.get(n, True))
