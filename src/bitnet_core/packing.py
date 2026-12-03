"""BitNet b1.58 Weight Packing & Memory Compression.

Implements lossless bit-packing for ternary weights {-1, 0, 1}:
1. 2-Bit Direct Packing: 4 ternary weights packed per uint8 byte (2 bits/weight).
   Mapping: 0 -> 00b (0), +1 -> 01b (1), -1 -> 10b (2).
   Provides 4x compression over int8 and 16x compression over float32.
2. Base-3 Radix Packing: 5 ternary weights packed per uint8 byte.
   Since 3^5 = 243 <= 256, 5 ternary values fit perfectly in an 8-bit unsigned integer.
   Achieves 8 / 5 = 1.60 bits/weight, asymptotically reaching the theoretical
   log2(3) approx 1.58496 bits/weight limit of 1.58-bit LLMs.
"""

from __future__ import annotations
import numpy as np
from typing import Tuple


def pack_weights_2bit(w_quant: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    r"""Pack ternary {-1, 0, 1} array into 2-bit unsigned integers (4 weights per byte).

    Encoding table:
         0  -> 00 (0)
        +1  -> 01 (1)
        -1  -> 10 (2)

    Args:
        w_quant: Integer array containing strictly {-1, 0, 1}.

    Returns:
        Tuple of (packed_uint8_array, original_shape).
    """
    orig_shape = w_quant.shape
    flat = w_quant.ravel().astype(np.int8)
    n = flat.size

    # Map {-1, 0, 1} -> {2, 0, 1}
    # 0 -> 0, 1 -> 1, -1 -> 2
    encoded = np.zeros(n, dtype=np.uint8)
    encoded[flat == 1] = 1
    encoded[flat == -1] = 2

    pad_len = (4 - (n % 4)) % 4
    if pad_len > 0:
        encoded = np.pad(encoded, (0, pad_len), mode='constant', constant_values=0)

    reshaped = encoded.reshape(-1, 4)
    packed = (
        (reshaped[:, 0] & 0x03) |
        ((reshaped[:, 1] & 0x03) << 2) |
        ((reshaped[:, 2] & 0x03) << 4) |
        ((reshaped[:, 3] & 0x03) << 6)
    ).astype(np.uint8)

    return packed, orig_shape


def unpack_weights_2bit(packed: np.ndarray, orig_shape: Tuple[int, ...]) -> np.ndarray:
    r"""Unpack 2-bit encoded uint8 array back to ternary {-1, 0, 1} array.

    Decoding table:
        00 (0) -> 0
        01 (1) -> +1
        10 (2) -> -1
        11 (3) -> 0 (reserved / padding)

    Args:
        packed: 1D uint8 array of packed weights.
        orig_shape: Original tensor shape before packing.

    Returns:
        Reconstructed int8 array with shape orig_shape.
    """
    p = packed.astype(np.uint8)
    n_elements = int(np.prod(orig_shape))

    w0 = p & 0x03
    w1 = (p >> 2) & 0x03
    w2 = (p >> 4) & 0x03
    w3 = (p >> 6) & 0x03

    unpacked_code = np.stack([w0, w1, w2, w3], axis=1).ravel()[:n_elements]

    out = np.zeros(n_elements, dtype=np.int8)
    out[unpacked_code == 1] = 1
    out[unpacked_code == 2] = -1
    return out.reshape(orig_shape)


def pack_weights_radix3(w_quant: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    r"""Pack ternary {-1, 0, 1} array using Base-3 Radix packing (5 weights per byte).

    Math:
        For weights (w_0, w_1, w_2, w_3, w_4) where w_i in {-1, 0, 1}:
        Shift to c_i = w_i + 1 in {0, 1, 2}.
        Val = c_0 + c_1 * 3 + c_2 * 9 + c_3 * 27 + c_4 * 81
        Max Val = 2 * (1 + 3 + 9 + 27 + 81) = 2 * 121 = 242 <= 255 (fits in 1 byte).
        Storage density: 8 bits / 5 weights = 1.6 bits/weight.

    Args:
        w_quant: Integer array containing strictly {-1, 0, 1}.

    Returns:
        Tuple of (packed_uint8_array, original_shape).
    """
    orig_shape = w_quant.shape
    flat = w_quant.ravel().astype(np.int64)
    n = flat.size

    digits = flat + 1  # Map {-1, 0, 1} -> {0, 1, 2}
    pad_len = (5 - (n % 5)) % 5
    if pad_len > 0:
        digits = np.pad(digits, (0, pad_len), mode='constant', constant_values=1)  # pad with 0-weight (digit 1)

    blocks = digits.reshape(-1, 5)
    powers = np.array([1, 3, 9, 27, 81], dtype=np.int64)
    packed = np.sum(blocks * powers, axis=1).astype(np.uint8)
    return packed, orig_shape


def unpack_weights_radix3(packed: np.ndarray, orig_shape: Tuple[int, ...]) -> np.ndarray:
    r"""Unpack Base-3 Radix packed uint8 array back to ternary {-1, 0, 1} tensor.

    Args:
        packed: 1D uint8 array.
        orig_shape: Original tensor shape.

    Returns:
        Reconstructed int8 array with shape orig_shape.
    """
    vals = packed.astype(np.int64)
    n_elements = int(np.prod(orig_shape))

    d0 = vals % 3
    vals //= 3
    d1 = vals % 3
    vals //= 3
    d2 = vals % 3
    vals //= 3
    d3 = vals % 3
    vals //= 3
    d4 = vals % 3

    digits = np.stack([d0, d1, d2, d3, d4], axis=1).ravel()[:n_elements]
    out = (digits - 1).astype(np.int8)
    return out.reshape(orig_shape)
