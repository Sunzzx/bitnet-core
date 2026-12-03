"""BitNet b1.58 Neural Network Layers.

Implements:
- RMSNorm: Root Mean Square Layer Normalization.
- BitLinear: 1.58-bit Ternary Linear Layer with Straight-Through Estimator (STE)
  and native bit-packing support.
"""

from __future__ import annotations
import numpy as np
from typing import Optional, Tuple, Dict, Any
from .quant import absmean_quantize_weights, absmax_quantize_activations, dequantize
from .kernel import bit_gemm_fast, bit_gemm_pure_add
from .packing import pack_weights_2bit, unpack_weights_2bit, pack_weights_radix3, unpack_weights_radix3


class RMSNorm:
    r"""Root Mean Square Layer Normalization.

    Math:
        RMSNorm(x) = \frac{x}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.eps = eps
        self.weight = np.ones(dim, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_fp32 = np.asarray(x, dtype=np.float32)
        variance = np.mean(x_fp32 ** 2, axis=-1, keepdims=True)
        rsqrt = 1.0 / np.sqrt(variance + self.eps)
        return (x_fp32 * rsqrt * self.weight).astype(np.float32)


class BitLinear:
    r"""BitNet b1.58 Linear Layer.

    Replaces standard nn.Linear with 1.58-bit ternary weights {-1, 0, 1} and
    8-bit integer activations. Matrix multiplication is executed via integer
    additions/subtractions.

    Math:
        1. Sub-layer RMSNorm: x_norm = RMSNorm(x)
        2. Weight Quantization: W_quant, gamma = absmean_quantize_weights(W)
        3. Activation Quantization: x_quant, beta = absmax_quantize_activations(x_norm)
        4. Integer Add/Sub GEMM: y_int = BitGEMM(x_quant, W_quant)
        5. Dequantization: y = dequantize(y_int, gamma, beta)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        per_channel_weights: bool = True,
        eps: float = 1e-6,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.per_channel_weights = per_channel_weights
        self.eps = eps

        # Initialize weights with Xavier / Glorot uniform
        bound = np.sqrt(6.0 / (in_features + out_features))
        self.weight = np.random.uniform(-bound, bound, (out_features, in_features)).astype(np.float32)
        self.bias = np.zeros(out_features, dtype=np.float32) if bias else None

        # Pre-quantized / packed state for accelerated edge inference
        self.is_quantized: bool = False
        self.w_quant: Optional[np.ndarray] = None
        self.gamma: Optional[np.ndarray] = None
        self.packed_w: Optional[np.ndarray] = None
        self.packing_mode: Optional[str] = None

    def __call__(self, x: np.ndarray, use_pure_add: bool = False) -> np.ndarray:
        return self.forward(x, use_pure_add=use_pure_add)

    def quantize_and_pack(self, mode: str = "2bit") -> None:
        r"""Quantize weights to ternary {-1, 0, 1} and pack into compressed memory."""
        self.w_quant, self.gamma = absmean_quantize_weights(
            self.weight, per_channel=self.per_channel_weights, eps=self.eps
        )
        if mode == "2bit":
            self.packed_w, _ = pack_weights_2bit(self.w_quant)
        elif mode == "radix3":
            self.packed_w, _ = pack_weights_radix3(self.w_quant)
        else:
            raise ValueError(f"Unknown mode {mode}")
        self.packing_mode = mode
        self.is_quantized = True

    def forward(
        self,
        x: np.ndarray,
        use_pure_add: bool = False,
    ) -> np.ndarray:
        r"""Forward execution through BitLinear.

        Args:
            x: Input tensor (..., in_features).
            use_pure_add: If True, uses the mask-based addition-only kernel.

        Returns:
            Output tensor (..., out_features) in float32.
        """
        # 1. Weight quantization (or reuse pre-quantized state)
        if self.is_quantized and self.w_quant is not None and self.gamma is not None:
            w_quant = self.w_quant
            gamma = self.gamma
        else:
            w_quant, gamma = absmean_quantize_weights(
                self.weight, per_channel=self.per_channel_weights, eps=self.eps
            )

        # 2. Activation quantization (8-bit per-token absmax)
        x_quant, beta = absmax_quantize_activations(
            x, bits=8, per_token=True, eps=self.eps
        )

        # 3. Low-bit Addition/Subtraction GEMM
        if use_pure_add:
            y_int = bit_gemm_pure_add(x_quant, w_quant)
        else:
            y_int = bit_gemm_fast(x_quant, w_quant)

        # 4. Dequantize to floating point
        y = dequantize(y_int, gamma=gamma, beta=beta, bits=8)

        # 5. Optional bias
        if self.bias is not None:
            y = y + self.bias

        return y.astype(np.float32)

    def memory_footprint(self) -> Dict[str, int]:
        r"""Return memory footprint of weights in bytes across precisions."""
        fp32_bytes = self.weight.nbytes
        fp16_bytes = fp32_bytes // 2
        int8_bytes = self.out_features * self.in_features
        packed_2bit_bytes = int(np.ceil((self.out_features * self.in_features * 2) / 8))
        packed_radix3_bytes = int(np.ceil((self.out_features * self.in_features) / 5))

        return {
            "fp32_bytes": fp32_bytes,
            "fp16_bytes": fp16_bytes,
            "int8_bytes": int8_bytes,
            "packed_2bit_bytes": packed_2bit_bytes,
            "packed_radix3_bytes": packed_radix3_bytes,
            "compression_ratio_2bit": fp32_bytes / packed_2bit_bytes,
            "compression_ratio_radix3": fp32_bytes / packed_radix3_bytes,
        }
