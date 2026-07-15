"""superweights — find, manipulate and (selectively) train LLM Super Weights.

Reproduces:
  * Yu et al. (2024), "The Super Weight in Large Language Models"
    (arXiv:2411.07191) — detection, ablation, super activations.
  * Subramanian, Akinfaderin & Sehwag (2026, AWS / COLM 2026),
    "Super Weights in LLMs and the Failure of Selective Training"
    (arXiv:2607.08733) — selective fine-tuning of super-weight coordinates
    vs. random coordinates vs. LoRA.
"""

from .model_utils import load_model, get_down_proj_modules, model_summary
from .detect import (
    SuperWeight,
    record_down_proj_extremes,
    detect_super_weights,
    trace_super_activation,
)
from .manipulate import (
    SuperWeightEditor,
    remove_random_weights,
    SuperActivationPatcher,
)
from .evaluate import (
    load_wikitext,
    perplexity,
    generate_text,
    zero_shot_suite,
    stopword_mass,
    RANDOM_BASELINES,
)
from .training import (
    CoordinateSet,
    super_weight_coordinates,
    neighborhood_coordinates,
    random_coordinates,
    SelectiveTrainer,
    LoRAInjector,
    make_lm_batches,
)
from . import known
from . import plotting

__version__ = "0.1.0"

__all__ = [
    "load_model",
    "get_down_proj_modules",
    "model_summary",
    "SuperWeight",
    "record_down_proj_extremes",
    "detect_super_weights",
    "trace_super_activation",
    "SuperWeightEditor",
    "remove_random_weights",
    "SuperActivationPatcher",
    "load_wikitext",
    "perplexity",
    "generate_text",
    "zero_shot_suite",
    "stopword_mass",
    "RANDOM_BASELINES",
    "CoordinateSet",
    "super_weight_coordinates",
    "neighborhood_coordinates",
    "random_coordinates",
    "SelectiveTrainer",
    "LoRAInjector",
    "make_lm_batches",
    "known",
    "plotting",
]
