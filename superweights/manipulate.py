"""Interventions on super weights — the "play with them" toolbox.

All edits are reversible: every object stores the original values and
restores them via ``restore()`` or on context-manager exit.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import nn

from .detect import SuperWeight
from .model_utils import get_down_proj_modules, get_module_by_name


class SuperWeightEditor:
    """Zero, scale or overwrite a set of super weights — reversibly.

    >>> editor = SuperWeightEditor(model, sws)
    >>> with editor.removed():           # temporarily zeroed
    ...     print(generate_text(model, tok, "Paris is"))
    >>> editor.scale(1.5)                # persistent until restore()
    >>> editor.restore()
    """

    def __init__(self, model: nn.Module, super_weights: Sequence[SuperWeight]):
        self.model = model
        self.super_weights = list(super_weights)
        self._targets: List[Tuple[nn.Linear, int, int]] = []
        self._original: List[torch.Tensor] = []
        for sw in self.super_weights:
            module = get_module_by_name(model, sw.module)
            self._targets.append((module, sw.row, sw.col))
            self._original.append(module.weight[sw.row, sw.col].detach().clone())

    @torch.no_grad()
    def zero(self) -> "SuperWeightEditor":
        for module, r, c in self._targets:
            module.weight[r, c] = 0.0
        return self

    @torch.no_grad()
    def scale(self, factor: float) -> "SuperWeightEditor":
        """Set each super weight to ``factor * original`` (idempotent)."""
        for (module, r, c), orig in zip(self._targets, self._original):
            module.weight[r, c] = orig * factor
        return self

    @torch.no_grad()
    def set_value(self, value: float) -> "SuperWeightEditor":
        for module, r, c in self._targets:
            module.weight[r, c] = value
        return self

    @torch.no_grad()
    def restore(self) -> "SuperWeightEditor":
        for (module, r, c), orig in zip(self._targets, self._original):
            module.weight[r, c] = orig
        return self

    def current_values(self) -> List[float]:
        return [float(m.weight.detach()[r, c]) for m, r, c in self._targets]

    @contextlib.contextmanager
    def removed(self):
        try:
            yield self.zero()
        finally:
            self.restore()

    @contextlib.contextmanager
    def scaled(self, factor: float):
        try:
            yield self.scale(factor)
        finally:
            self.restore()


class RandomAblation:
    """Zero ``n`` random entries of one down_proj matrix (control experiment:
    Yu et al. show that removing thousands of ordinary — even large — weights
    hurts far less than removing the one super weight)."""

    def __init__(
        self,
        model: nn.Module,
        layer: int,
        n: int,
        seed: int = 0,
        exclude: Optional[Sequence[Tuple[int, int]]] = None,
        largest: bool = False,
    ):
        name, module = get_down_proj_modules(model)[layer]
        self.module_name = name
        self.module = module
        numel = module.weight.numel()
        n_cols = module.weight.shape[1]
        excluded: Set[int] = {r * n_cols + c for r, c in (exclude or [])}

        if largest:
            # take the n largest-magnitude weights (excluding the super weights)
            flat = module.weight.detach().float().abs().flatten()
            order = torch.argsort(flat, descending=True)
            idx = [int(i) for i in order.tolist() if int(i) not in excluded][:n]
            self.flat_indices = torch.tensor(idx, dtype=torch.long)
        else:
            g = torch.Generator().manual_seed(seed)
            perm = torch.randperm(numel, generator=g)
            idx = [int(i) for i in perm.tolist() if int(i) not in excluded][:n]
            self.flat_indices = torch.tensor(idx, dtype=torch.long)

        self.rows = self.flat_indices // n_cols
        self.cols = self.flat_indices % n_cols
        self._original = module.weight.detach()[self.rows, self.cols].clone()
        self._applied = False

    @torch.no_grad()
    def apply(self) -> "RandomAblation":
        self.module.weight[self.rows, self.cols] = 0.0
        self._applied = True
        return self

    @torch.no_grad()
    def restore(self) -> "RandomAblation":
        if self._applied:
            self.module.weight[self.rows, self.cols] = self._original.to(
                self.module.weight.dtype
            )
            self._applied = False
        return self

    def __enter__(self):
        return self.apply()

    def __exit__(self, *exc):
        self.restore()
        return False


def remove_random_weights(
    model: nn.Module,
    layer: int,
    n: int,
    seed: int = 0,
    exclude: Optional[Sequence[Tuple[int, int]]] = None,
    largest: bool = False,
) -> RandomAblation:
    """Convenience constructor, see :class:`RandomAblation` (call ``.apply()``
    or use as a context manager)."""
    return RandomAblation(model, layer, n, seed=seed, exclude=exclude, largest=largest)


class SuperActivationPatcher:
    """Remove the super weight BUT re-inject its super activation.

    Yu et al. (Sec. 3.2) show that most of the super weight's importance is
    mediated by the super activation it creates: zeroing W[row, col] while
    restoring Y[..., row] to its usual value at the down_proj output recovers
    most of the lost quality. This class implements exactly that intervention.
    """

    def __init__(self, model: nn.Module, sw: SuperWeight, value: Optional[float] = None):
        self.model = model
        self.sw = sw
        self.value = float(value if value is not None else sw.output_value)
        self.module = get_module_by_name(model, sw.module)
        self._handle = None
        self._editor = SuperWeightEditor(model, [sw])

    def attach(self) -> "SuperActivationPatcher":
        self._editor.zero()
        row, value = self.sw.row, self.value

        def hook(module, args, output):
            output = output.clone()
            output[..., row] = value
            return output

        self._handle = self.module.register_forward_hook(hook)
        return self

    def remove(self) -> "SuperActivationPatcher":
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._editor.restore()
        return self

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.remove()
        return False
