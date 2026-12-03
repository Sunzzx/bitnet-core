"""BitNet-Core: 1.58-bit Ternary Quantization Inference Engine.

Pure NumPy implementation of BitNet b1.58 with ternary weights {-1, 0, 1},
8-bit activations, addition-subtraction matrix multiplication kernels,
lossless bit-packing, and full causal transformer language modeling.
"""

from __future__ import annotations

from .quant import (
    absmean_quantize_weights,
    absmax_quantize_activations,
    dequantize,
)
from .packing import (
    pack_weights_2bit,
    unpack_weights_2bit,
    pack_weights_radix3,
    unpack_weights_radix3,
)
from .kernel import (
    bit_gemm_pure_add,
    bit_gemm_fast,
    bit_gemm_packed,
    compute_energy_savings,
)
from .layers import (
    RMSNorm,
    BitLinear,
)
from .attention import (
    BitMultiHeadAttention,
)
from .transformer import (
    BitNetConfig,
    BitFeedForward,
    BitTransformerBlock,
    BitNetForCausalLM,
)

__version__ = "0.1.0"

__all__ = [
    "absmean_quantize_weights",
    "absmax_quantize_activations",
    "dequantize",
    "pack_weights_2bit",
    "unpack_weights_2bit",
    "pack_weights_radix3",
    "unpack_weights_radix3",
    "bit_gemm_pure_add",
    "bit_gemm_fast",
    "bit_gemm_packed",
    "compute_energy_savings",
    "RMSNorm",
    "BitLinear",
    "BitMultiHeadAttention",
    "BitNetConfig",
    "BitFeedForward",
    "BitTransformerBlock",
    "BitNetForCausalLM",
]
