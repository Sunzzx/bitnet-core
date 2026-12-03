"""BitNet b1.58 Addition-Subtraction Low-Bit GEMM Kernel.

In BitNet b1.58, floating-point multiplications in matrix multiplication (GEMM)
are entirely eliminated. Since weights W in {-1, 0, 1} and activations X in [-127, 127],
the inner product is computed purely through integer additions and subtractions:

    Y_ik = sum_{j: W_kj = +1} X_ij - sum_{j: W_kj = -1} X_ij

This module provides:
1. bit_gemm_pure_add: Verification kernel proving 0 multiplications.
2. bit_gemm_fast: High-throughput int32 accumulator GEMM.
3. Energy & Operations accounting based on CMOS 7nm energy profiles.
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Any, Tuple
from .packing import unpack_weights_2bit, unpack_weights_radix3


# Energy consumption constants in picoJoules (pJ) per operation at 7nm / 28nm CMOS
# Source: Mark Horowitz (ISSCC 2014), BitNet b1.58 (Ma et al. 2024)
ENERGY_PJ = {
    "fp32_add": 0.9,
    "fp32_mul": 3.7,
    "fp32_fma": 4.6,
    "fp16_add": 0.4,
    "fp16_mul": 1.1,
    "fp16_fma": 1.5,
    "int8_add": 0.03,
    "int8_mul": 0.20,
    "ternary_add_sub": 0.03,  # Pure int8 add/sub with ternary mask
}


def bit_gemm_pure_add(x_quant: np.ndarray, w_quant: np.ndarray) -> np.ndarray:
    r"""Matrix multiplication using strictly addition and subtraction (zero multiplications).

    Args:
        x_quant: Quantized activations (..., K) with dtype int8/int32.
        w_quant: Quantized weights (N, K) with values in {-1, 0, 1}.

    Returns:
        Accumulated integer product (..., N) with dtype int32.
    """
    x_shape = x_quant.shape
    k = x_shape[-1]
    n, k_w = w_quant.shape
    if k != k_w:
        raise ValueError(f"Inner dimension mismatch: X has {k}, W has {k_w}")

    x_flat = x_quant.reshape(-1, k).astype(np.int32)
    batch_size = x_flat.shape[0]
    y_out = np.zeros((batch_size, n), dtype=np.int32)

    # Prove arithmetic: for each output neuron, compute positive additions minus negative additions
    pos_mask = (w_quant == 1)   # (N, K) boolean
    neg_mask = (w_quant == -1)  # (N, K) boolean

    for i in range(n):
        # Broadcast select and sum
        pos_idx = np.where(pos_mask[i])[0]
        neg_idx = np.where(neg_mask[i])[0]

        sum_pos = np.sum(x_flat[:, pos_idx], axis=1) if len(pos_idx) > 0 else 0
        sum_neg = np.sum(x_flat[:, neg_idx], axis=1) if len(neg_idx) > 0 else 0
        y_out[:, i] = sum_pos - sum_neg

    out_shape = x_shape[:-1] + (n,)
    return y_out.reshape(out_shape)


def bit_gemm_fast(x_quant: np.ndarray, w_quant: np.ndarray) -> np.ndarray:
    r"""Vectorized high-throughput integer matrix multiplication.

    Args:
        x_quant: Quantized activations (..., K) with dtype int8.
        w_quant: Quantized weights (N, K) with values in {-1, 0, 1}.

    Returns:
        Output tensor (..., N) with int32 accumulator.
    """
    # NumPy dot uses BLAS integer or hardware instructions
    x_int = np.asarray(x_quant, dtype=np.int32)
    w_int = np.asarray(w_quant, dtype=np.int32)
    return np.matmul(x_int, w_int.T)


def bit_gemm_packed(
    x_quant: np.ndarray,
    packed_w: np.ndarray,
    w_shape: Tuple[int, ...],
    mode: str = "2bit",
) -> np.ndarray:
    r"""GEMM executed from compressed packed ternary weights.

    Args:
        x_quant: Quantized activations (..., K).
        packed_w: Packed uint8 weights array.
        w_shape: Unpacked weight shape (N, K).
        mode: Packing mode ('2bit' or 'radix3').

    Returns:
        Accumulated integer product (..., N).
    """
    if mode == "2bit":
        w_unpacked = unpack_weights_2bit(packed_w, w_shape)
    elif mode == "radix3":
        w_unpacked = unpack_weights_radix3(packed_w, w_shape)
    else:
        raise ValueError(f"Unknown packing mode: {mode}")

    return bit_gemm_fast(x_quant, w_unpacked)


def compute_energy_savings(
    batch_tokens: int,
    d_in: int,
    d_out: int,
) -> Dict[str, Any]:
    r"""Calculate theoretical energy consumption and speedup comparing FP16/FP32 to BitNet b1.58.

    In standard linear layer (Y = XW):
        Multiplications = M * N * K
        Additions = M * N * (K - 1)

    In BitNet b1.58:
        Multiplications = 0
        Additions / Subtractions = M * N * (K_active)
    """
    m = batch_tokens
    k = d_in
    n = d_out
    num_ops = m * n * k

    # Energy calculations
    fp32_energy_pj = num_ops * ENERGY_PJ["fp32_fma"]
    fp16_energy_pj = num_ops * ENERGY_PJ["fp16_fma"]
    bitnet_energy_pj = num_ops * ENERGY_PJ["ternary_add_sub"]

    energy_savings_vs_fp16 = fp16_energy_pj / max(bitnet_energy_pj, 1e-9)
    energy_savings_vs_fp32 = fp32_energy_pj / max(bitnet_energy_pj, 1e-9)

    # Memory footprint
    fp32_bytes = n * k * 4
    fp16_bytes = n * k * 2
    bitnet_2bit_bytes = int(np.ceil((n * k * 2) / 8))
    bitnet_radix3_bytes = int(np.ceil((n * k) / 5))

    return {
        "dimensions": {"batch_tokens": m, "d_in": k, "d_out": n},
        "operations": {
            "standard_fma_ops": num_ops,
            "bitnet_add_sub_ops": num_ops,
            "bitnet_multiplications": 0,
        },
        "energy_joules": {
            "fp32_joules": fp32_energy_pj * 1e-12,
            "fp16_joules": fp16_energy_pj * 1e-12,
            "bitnet_joules": bitnet_energy_pj * 1e-12,
        },
        "energy_savings_factor": {
            "vs_fp16": round(energy_savings_vs_fp16, 2),
            "vs_fp32": round(energy_savings_vs_fp32, 2),
        },
        "weight_memory_bytes": {
            "fp32": fp32_bytes,
            "fp16": fp16_bytes,
            "bitnet_2bit": bitnet_2bit_bytes,
            "bitnet_radix3": bitnet_radix3_bytes,
            "compression_ratio_vs_fp16": round(fp16_bytes / bitnet_2bit_bytes, 2),
            "compression_ratio_vs_fp32": round(fp32_bytes / bitnet_2bit_bytes, 2),
        },
    }
