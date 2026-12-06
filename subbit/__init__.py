"""subbit-runtime: Sub-1-bit LLM compression and fused Triton inference engine."""

from subbit.format import (
    load_subbit_checkpoint,
    pack_binary_matrix,
    save_subbit_checkpoint,
    unpack_binary_matrix,
)
from subbit.layers import FactorizedBinaryLinear, LatentKVCache
from subbit.model import SubBitConfig, SubBitForCausalLM
from subbit.quantize import (
    STEQuantLinear,
    evaluate_perplexity,
    quantize_model_blockwise,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "FactorizedBinaryLinear",
    "LatentKVCache",
    "STEQuantLinear",
    "SubBitConfig",
    "SubBitForCausalLM",
    "evaluate_perplexity",
    "load_subbit_checkpoint",
    "pack_binary_matrix",
    "quantize_model_blockwise",
    "save_subbit_checkpoint",
    "unpack_binary_matrix",
]