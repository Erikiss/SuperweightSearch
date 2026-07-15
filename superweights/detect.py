"""Super-weight detection (Yu et al. 2024, arXiv:2411.07191, Section 3).

The method needs a SINGLE forward pass: super weights create "super
activations" — extreme outliers at the OUTPUT of an early-layer
``mlp.down_proj``. Because ``Y = W @ X``, a spike at output channel ``i``
co-occurring with a spike at input channel ``j`` implicates the single
matrix entry ``W[i, j]``. Super weights are found iteratively: zero the
candidate, run again, repeat until no extreme output spike remains.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .model_utils import (
    default_detection_text,
    get_down_proj_modules,
    model_device,
)


@dataclass
class SuperWeight:
    """One detected super weight: ``down_proj.weight[row, col]`` of a layer."""

    layer: int
    module: str          # qualified module name, e.g. "model.layers.1.mlp.down_proj"
    row: int             # output channel (d_model index) — the super-activation channel
    col: int             # input channel (d_ff index)
    weight_value: float  # original (signed) weight value
    input_value: float   # signed input activation X[col] at the peak token
    output_value: float  # signed output activation Y[row] at the peak token (super activation)
    iteration: int = 0   # in which detection round it was found

    def coords(self) -> Tuple[int, int]:
        return (self.row, self.col)

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"layer {self.layer:>2}  {self.module}.weight[{self.row}, {self.col}] "
            f"= {self.weight_value:+.4f}   (input {self.input_value:+.1f}, "
            f"output {self.output_value:+.1f})"
        )


@dataclass
class LayerExtremes:
    """Per-layer statistics of one forward pass through down_proj."""

    layer: int
    module: str
    in_max: torch.Tensor          # [d_ff]  max_over_tokens |X|, float32 cpu
    out_max: torch.Tensor         # [d_model] max_over_tokens |Y|, float32 cpu
    peak_token: int               # token position of the global |Y| peak
    peak_row: int                 # output channel of the global |Y| peak
    peak_out_value: float         # signed Y at (peak_token, peak_row)
    peak_col: int                 # input channel with max |X| at peak_token
    peak_in_value: float          # signed X at (peak_token, peak_col)


@dataclass
class DetectionReport:
    """Everything the detector saw — keep it for plotting/interpretation."""

    passes: List[Dict[int, LayerExtremes]] = field(default_factory=list)
    peak_history: List[float] = field(default_factory=list)  # global max |Y| per pass
    stop_threshold: float = 0.0
    text: str = ""

    def first_pass(self) -> Dict[int, LayerExtremes]:
        return self.passes[0]


@torch.no_grad()
def record_down_proj_extremes(
    model: nn.Module,
    tokenizer=None,
    text: Optional[str] = None,
    input_ids: Optional[torch.Tensor] = None,
    max_tokens: int = 256,
) -> Dict[int, LayerExtremes]:
    """One forward pass; record per-channel |input| / |output| maxima of every
    down_proj, plus the exact location and signed values of the global output
    peak per layer. This is the raw signal super weights are detected from.
    """
    if input_ids is None:
        if tokenizer is None:
            raise ValueError("Pass either input_ids or a tokenizer (+ optional text).")
        text = text if text is not None else default_detection_text()
        input_ids = tokenizer(text, return_tensors="pt").input_ids
    input_ids = input_ids[:, :max_tokens].to(model_device(model))

    down = get_down_proj_modules(model)
    extremes: Dict[int, LayerExtremes] = {}
    handles = []

    def make_hook(layer: int, name: str):
        def hook(module, args, output):
            x = args[0].detach().float()   # [b, s, d_ff]
            y = output.detach().float()    # [b, s, d_model]
            x2 = x.flatten(0, -2)          # [tokens, d_ff]
            y2 = y.flatten(0, -2)          # [tokens, d_model]
            flat = y2.abs().argmax()
            t = int(flat // y2.shape[1])
            r = int(flat % y2.shape[1])
            c = int(x2[t].abs().argmax())
            extremes[layer] = LayerExtremes(
                layer=layer,
                module=name,
                in_max=x2.abs().amax(dim=0).cpu(),
                out_max=y2.abs().amax(dim=0).cpu(),
                peak_token=t,
                peak_row=r,
                peak_out_value=float(y2[t, r]),
                peak_col=c,
                peak_in_value=float(x2[t, c]),
            )
        return hook

    for layer, (name, module) in down.items():
        handles.append(module.register_forward_hook(make_hook(layer, name)))
    try:
        model(input_ids)
    finally:
        for h in handles:
            h.remove()
    return extremes


@torch.no_grad()
def detect_super_weights(
    model: nn.Module,
    tokenizer=None,
    text: Optional[str] = None,
    input_ids: Optional[torch.Tensor] = None,
    max_iterations: int = 10,
    min_spike: float = 50.0,
    stop_ratio: float = 0.2,
    verbose: bool = True,
) -> Tuple[List[SuperWeight], DetectionReport]:
    """Iterative super-weight search (restores all weights before returning).

    Stopping rule: after the first pass sets ``peak0`` (the global max |Y|),
    we accept candidates while the current peak >= max(min_spike,
    stop_ratio * peak0). A model without super weights therefore yields an
    empty list instead of noise. Both thresholds are heuristics standing in
    for the visual "spike" criterion of Yu et al.; the notebook verifies every
    candidate by measuring the damage its removal causes.
    """
    report = DetectionReport(text=text or "")
    found: List[SuperWeight] = []
    zeroed: List[Tuple[nn.Linear, int, int, torch.Tensor]] = []
    down = get_down_proj_modules(model)

    try:
        for it in range(max_iterations):
            extremes = record_down_proj_extremes(
                model, tokenizer=tokenizer, text=text, input_ids=input_ids
            )
            report.passes.append(extremes)
            layer = max(extremes, key=lambda l: float(extremes[l].out_max.max()))
            ext = extremes[layer]
            peak = float(ext.out_max.max())
            report.peak_history.append(peak)

            if it == 0:
                report.stop_threshold = max(min_spike, stop_ratio * peak)
            if peak < report.stop_threshold:
                if verbose:
                    print(
                        f"pass {it}: max |down_proj output| = {peak:.1f} "
                        f"< threshold {report.stop_threshold:.1f} — stop."
                    )
                break

            name, module = down[layer]
            row, col = ext.peak_row, ext.peak_col
            sw = SuperWeight(
                layer=layer,
                module=name,
                row=row,
                col=col,
                weight_value=float(module.weight[row, col]),
                input_value=ext.peak_in_value,
                output_value=ext.peak_out_value,
                iteration=it,
            )
            found.append(sw)
            if verbose:
                print(f"pass {it}: peak |output| = {peak:.1f}  ->  {sw}")

            # temporarily zero it so the next pass can reveal further super weights
            zeroed.append((module, row, col, module.weight[row, col].detach().clone()))
            module.weight[row, col] = 0.0
    finally:
        for module, row, col, value in reversed(zeroed):
            module.weight[row, col] = value

    return found, report


@torch.no_grad()
def trace_super_activation(
    model: nn.Module,
    tokenizer,
    channel: int,
    text: Optional[str] = None,
    max_tokens: int = 256,
) -> Dict[str, "object"]:
    """Follow one residual-stream channel through all layers.

    Returns per layer: the signed value with max magnitude on ``channel``
    (the super-activation channel = the super weight's row) and, for context,
    the global max |hidden| over all channels. Yu et al. Fig. 5: the super
    activation appears right after the super-weight layer and persists at
    roughly constant magnitude through the entire network.
    """
    text = text if text is not None else default_detection_text()
    input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens]
    input_ids = input_ids.to(model_device(model))
    out = model(input_ids, output_hidden_states=True)
    channel_value, global_max = [], []
    for hs in out.hidden_states:  # embeddings + after each layer
        h = hs[0].float()  # [s, d_model]
        ch = h[:, channel]
        channel_value.append(float(ch[ch.abs().argmax()]))
        global_max.append(float(h.abs().max()))
    return {
        "channel": channel,
        "channel_value": channel_value,  # len = n_layers + 1 (embeddings first)
        "global_max": global_max,
        "tokens": tokenizer.convert_ids_to_tokens(input_ids[0]),
    }
