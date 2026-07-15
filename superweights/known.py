"""Reference super-weight coordinates reported by Yu et al. (2024),
"The Super Weight in Large Language Models" (arXiv:2411.07191), Table 1.

IMPORTANT: the authoritative source in this repo is always
``detect_super_weights`` — it re-derives the coordinates from scratch in a
few seconds. The entries below are only used to cross-check the detector.
Entries with ``verified=False`` were transcribed from memory of the paper and
may be imprecise; a detector/reference mismatch on those is most likely a
transcription issue here, not a detector bug.

Coordinates are (layer, row, col) of ``model.layers[layer].mlp.down_proj.weight``,
i.e. row = output channel (d_model), col = input channel (d_ff).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class KnownSuperWeight:
    layer: int
    row: int
    col: int
    verified: bool  # True: double-checked against the paper; False: from memory


KNOWN: Dict[str, List[KnownSuperWeight]] = {
    # --- reasonably confident transcriptions -------------------------------
    "huggyllama/llama-7b": [KnownSuperWeight(2, 3968, 7003, True)],
    "mistralai/Mistral-7B-v0.1": [KnownSuperWeight(1, 2070, 7310, True)],
    "meta-llama/Llama-2-7b-hf": [KnownSuperWeight(1, 2533, 7890, False)],
    # --- transcribed from memory — verify with the detector ----------------
    "allenai/OLMo-1B-0724-hf": [
        KnownSuperWeight(1, 1764, 1710, False),
        KnownSuperWeight(1, 1764, 8041, False),
    ],
    "allenai/OLMo-7B-0724-hf": [
        KnownSuperWeight(1, 269, 7467, False),
        KnownSuperWeight(2, 269, 8275, False),
        KnownSuperWeight(7, 269, 453, False),
    ],
    "microsoft/Phi-3-mini-4k-instruct": [
        KnownSuperWeight(2, 525, 808, False),
        KnownSuperWeight(2, 1693, 808, False),
        KnownSuperWeight(2, 441, 808, False),
    ],
}


def lookup(model_id: str) -> Optional[List[KnownSuperWeight]]:
    """Reference coordinates for a model id (None if we have none)."""
    return KNOWN.get(model_id)


def compare(model_id: str, detected) -> str:
    """Human-readable comparison of detected vs. reference coordinates."""
    ref = lookup(model_id)
    if ref is None:
        return f"No reference coordinates stored for {model_id} — detection stands alone."
    det = {(sw.layer, sw.row, sw.col) for sw in detected}
    lines = []
    for k in ref:
        hit = (k.layer, k.row, k.col) in det
        tag = "MATCH " if hit else "MISS  "
        conf = "" if k.verified else "  [reference transcribed from memory]"
        lines.append(f"{tag} layer {k.layer:>2} [{k.row}, {k.col}]{conf}")
    extra = det - {(k.layer, k.row, k.col) for k in ref}
    for layer, row, col in sorted(extra):
        lines.append(f"EXTRA  layer {layer:>2} [{row}, {col}]  (detected, not in reference)")
    return "\n".join(lines)
