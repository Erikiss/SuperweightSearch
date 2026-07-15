"""Model loading and architecture helpers.

Everything here is deliberately architecture-agnostic: we locate the MLP
"down projection" (the second MLP matrix, d_ff -> d_model) by module name so
that Llama, Mistral, OLMo, Qwen, Gemma and Phi all work with the same code.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import torch
from torch import nn

# Module-name suffixes that identify the MLP down projection in common
# decoder architectures (all of them nn.Linear with weight [d_model, d_ff]).
DOWN_PROJ_PATTERNS = (
    r"mlp\.down_proj$",      # Llama / Mistral / OLMo / Qwen / Gemma / Phi-3
    r"mlp\.dense_4h_to_h$",  # GPT-NeoX / Pythia
    r"mlp\.fc2$",            # Phi-1/2, OPT-style
    r"mlp\.w2$",             # some Mixtral / InternLM variants
)


def load_model(
    model_id: str,
    dtype: "torch.dtype | str" = "auto",
    device_map: str = "auto",
    trust_remote_code: bool = False,
):
    """Load a causal LM + tokenizer from the Hugging Face Hub.

    Returns (model, tokenizer). ``dtype='auto'`` resolves to bfloat16 on
    Ampere+ GPUs (e.g. the Colab A100), float16 on older GPUs, float32 on CPU.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype == "auto":
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    return model, tokenizer


def get_down_proj_modules(model: nn.Module) -> Dict[int, Tuple[str, nn.Linear]]:
    """Map layer index -> (qualified module name, down_proj Linear).

    The layer index is parsed from the module path (``...layers.<i>...``).
    Raises if the architecture has no recognizable down projection.
    """
    found: Dict[int, Tuple[str, nn.Linear]] = {}
    for name, module in model.named_modules():
        if not any(re.search(p, name) for p in DOWN_PROJ_PATTERNS):
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"Down projection {name} is {type(module).__name__}, not nn.Linear. "
                "GPT-2-style Conv1D layers are not supported."
            )
        m = re.search(r"(?:layers|h|blocks)\.(\d+)\.", name)
        if m is None:
            continue
        found[int(m.group(1))] = (name, module)
    if not found:
        raise ValueError(
            "No MLP down-projection modules found. Supported: Llama, Mistral, "
            "OLMo, Qwen, Gemma, Phi-3, GPT-NeoX (see DOWN_PROJ_PATTERNS)."
        )
    return dict(sorted(found.items()))


def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    module = model
    for part in name.split("."):
        module = getattr(module, part)
    return module


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def model_summary(model: nn.Module) -> str:
    """One-line description: layers, d_model, d_ff, parameter count."""
    down = get_down_proj_modules(model)
    n_layers = len(down)
    first = next(iter(down.values()))[1]
    d_model, d_ff = first.weight.shape
    n_params = sum(p.numel() for p in model.parameters())
    return (
        f"{model.config._name_or_path}: {n_layers} layers, "
        f"d_model={d_model}, d_ff={d_ff}, {n_params / 1e9:.2f}B params, "
        f"dtype={next(model.parameters()).dtype}"
    )


def default_detection_text() -> str:
    """Neutral English text used for the single detection forward pass.

    Yu et al. detect super weights with ONE forward pass over a plain prompt;
    the exact text barely matters because super activations appear on almost
    any natural-language input.
    """
    return (
        "The quick brown fox jumps over the lazy dog. Apple Inc. is an American "
        "multinational technology company headquartered in Cupertino, California. "
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in "
        "Paris, France. Water is composed of two hydrogen atoms and one oxygen atom. "
        "In 1969, Apollo 11 became the first crewed mission to land on the Moon."
    )


def resolve_layer_module_names(model: nn.Module, layers: List[int]) -> List[str]:
    """Qualified down_proj module names for the given layer indices."""
    down = get_down_proj_modules(model)
    missing = [l for l in layers if l not in down]
    if missing:
        raise KeyError(f"Layers {missing} not found (model has layers {sorted(down)}).")
    return [down[l][0] for l in layers]
