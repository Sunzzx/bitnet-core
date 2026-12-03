"""BitNet b1.58 Multi-Head Attention Mechanism.

Implements multi-head causal self-attention where all linear projections
(Q, K, V, O) are 1.58-bit BitLinear layers, featuring:
- Causal autoregressive masking
- Key-Value (KV) cache for fast O(1) step inference
- Native packed weight support
"""

from __future__ import annotations
import numpy as np
from typing import Optional, Tuple, Dict, Any
from .layers import BitLinear, RMSNorm


class BitMultiHeadAttention:
    r"""1.58-bit Multi-Head Causal Self-Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        eps: float = 1e-6,
    ):
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.eps = eps

        # BitLinear projections for Query, Key, Value, and Output
        self.q_proj = BitLinear(d_model, d_model, bias=False, eps=eps)
        self.k_proj = BitLinear(d_model, d_model, bias=False, eps=eps)
        self.v_proj = BitLinear(d_model, d_model, bias=False, eps=eps)
        self.out_proj = BitLinear(d_model, d_model, bias=False, eps=eps)

        # Pre-attention RMSNorm
        self.norm = RMSNorm(d_model, eps=eps)

    def __call__(
        self,
        x: np.ndarray,
        kv_cache: Optional[Dict[str, np.ndarray]] = None,
        use_cache: bool = False,
        causal: bool = True,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        return self.forward(x, kv_cache=kv_cache, use_cache=use_cache, causal=causal)

    def quantize_and_pack(self, mode: str = "2bit") -> None:
        r"""Compress all projection weights into packed format."""
        self.q_proj.quantize_and_pack(mode)
        self.k_proj.quantize_and_pack(mode)
        self.v_proj.quantize_and_pack(mode)
        self.out_proj.quantize_and_pack(mode)

    def forward(
        self,
        x: np.ndarray,
        kv_cache: Optional[Dict[str, np.ndarray]] = None,
        use_cache: bool = False,
        causal: bool = True,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        r"""Execute causal self-attention forward pass.

        Args:
            x: Input embeddings (batch, seq_len, d_model).
            kv_cache: Optional dict containing cached 'k' and 'v' tensors.
            use_cache: Whether to return updated kv_cache even if kv_cache was initially None.
            causal: Whether to apply lower-triangular causal attention mask.

        Returns:
            Tuple of (output_tensor, updated_kv_cache).
        """
        b, s, d = x.shape
        h = self.n_heads
        dk = self.d_k

        # 1. Pre-norm
        x_norm = self.norm(x)

        # 2. BitLinear Q, K, V projections
        q = self.q_proj(x_norm).reshape(b, s, h, dk).swapaxes(1, 2)  # (b, h, s, dk)
        k = self.k_proj(x_norm).reshape(b, s, h, dk).swapaxes(1, 2)  # (b, h, s, dk)
        v = self.v_proj(x_norm).reshape(b, s, h, dk).swapaxes(1, 2)  # (b, h, s, dk)

        # 3. KV Cache update for autoregressive generation
        if use_cache or kv_cache is not None:
            if kv_cache is not None and "k" in kv_cache and "v" in kv_cache:
                k = np.concatenate([kv_cache["k"], k], axis=2)
                v = np.concatenate([kv_cache["v"], v], axis=2)
            kv_cache = {"k": k, "v": v}

        seq_k = k.shape[2]

        # 4. Scaled Dot-Product Attention
        # Scores: (b, h, s, seq_k)
        scores = np.matmul(q, k.swapaxes(-1, -2)) / np.sqrt(dk)

        # 5. Causal mask
        if causal and s > 1:
            # Standard causal mask where token i can only attend to j <= i
            mask = np.triu(np.ones((s, seq_k), dtype=bool), k=seq_k - s + 1)
            scores = np.where(mask, -1e9, scores)

        # Softmax with numerical stability subtraction
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_probs = exp_scores / (np.sum(exp_scores, axis=-1, keepdims=True) + self.eps)

        # Context output: (b, h, s, dk)
        context = np.matmul(attn_probs, v)
        context = context.swapaxes(1, 2).reshape(b, s, d)  # (b, s, d)

        # 6. Output projection
        out = self.out_proj(context)
        return out, kv_cache
