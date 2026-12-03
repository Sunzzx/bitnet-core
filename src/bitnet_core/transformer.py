"""BitNet b1.58 Causal Transformer & Language Model.

Implements complete end-to-end 1.58-bit Causal Transformer Architecture:
- SwiGLU Feed-Forward Networks with ternary BitLinear projections
- Residual Pre-Norm Transformer Blocks
- BitNetForCausalLM language model with generation & KV caching
- Comprehensive parameter count and memory compression diagnostics
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
from .layers import BitLinear, RMSNorm
from .attention import BitMultiHeadAttention


@dataclass
class BitNetConfig:
    """Hyperparameter configuration for BitNet b1.58 models."""
    vocab_size: int = 1000
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_seq_len: int = 512
    eps: float = 1e-6
    tie_word_embeddings: bool = False


class BitFeedForward:
    r"""SwiGLU Feedforward Network with 1.58-bit ternary projections."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-6):
        self.d_model = d_model
        self.d_ff = d_ff
        self.norm = RMSNorm(d_model, eps=eps)
        self.w_gate = BitLinear(d_model, d_ff, bias=False, eps=eps)
        self.w_up = BitLinear(d_model, d_ff, bias=False, eps=eps)
        self.w_down = BitLinear(d_ff, d_model, bias=False, eps=eps)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def quantize_and_pack(self, mode: str = "2bit") -> None:
        self.w_gate.quantize_and_pack(mode)
        self.w_up.quantize_and_pack(mode)
        self.w_down.quantize_and_pack(mode)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_norm = self.norm(x)
        gate = self.w_gate(x_norm)
        up = self.w_up(x_norm)
        # SiLU activation: x * sigmoid(x)
        silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -20.0, 20.0)))
        hidden = silu_gate * up
        return self.w_down(hidden)


class BitTransformerBlock:
    r"""Single Pre-Norm 1.58-bit Transformer Block."""

    def __init__(self, config: BitNetConfig):
        self.attn = BitMultiHeadAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            eps=config.eps,
        )
        self.ffn = BitFeedForward(
            d_model=config.d_model,
            d_ff=config.d_ff,
            eps=config.eps,
        )

    def __call__(
        self,
        x: np.ndarray,
        kv_cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        return self.forward(x, kv_cache=kv_cache)

    def quantize_and_pack(self, mode: str = "2bit") -> None:
        self.attn.quantize_and_pack(mode)
        self.ffn.quantize_and_pack(mode)

    def forward(
        self,
        x: np.ndarray,
        kv_cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        # Pre-norm Self-Attention with residual connection
        attn_out, kv_cache = self.attn(x, kv_cache=kv_cache, causal=True)
        h = x + attn_out
        # Pre-norm FFN with residual connection
        ffn_out = self.ffn(h)
        out = h + ffn_out
        return out, kv_cache


class BitNetForCausalLM:
    r"""Complete 1.58-bit Causal Language Model."""

    def __init__(self, config: BitNetConfig):
        self.config = config
        # Embedding table is standard FP32 / INT8 lookup
        bound = np.sqrt(1.0 / config.d_model)
        self.embed_tokens = np.random.uniform(
            -bound, bound, (config.vocab_size, config.d_model)
        ).astype(np.float32)

        # Learned positional embeddings
        self.embed_positions = np.random.uniform(
            -bound, bound, (config.max_seq_len, config.d_model)
        ).astype(np.float32)

        self.layers: List[BitTransformerBlock] = [
            BitTransformerBlock(config) for _ in range(config.n_layers)
        ]
        self.norm = RMSNorm(config.d_model, eps=config.eps)
        self.lm_head = BitLinear(config.d_model, config.vocab_size, bias=False, eps=config.eps)

    def __call__(
        self,
        input_ids: np.ndarray,
        kv_caches: Optional[List[Dict[str, np.ndarray]]] = None,
        past_length: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
        return self.forward(input_ids, kv_caches=kv_caches, past_length=past_length)

    def quantize_and_pack(self, mode: str = "2bit") -> None:
        r"""Compress all transformer layers and LM head to packed format."""
        for layer in self.layers:
            layer.quantize_and_pack(mode)
        self.lm_head.quantize_and_pack(mode)

    def forward(
        self,
        input_ids: np.ndarray,
        kv_caches: Optional[List[Dict[str, np.ndarray]]] = None,
        past_length: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
        r"""Forward pass returning logits for next-token prediction.

        Args:
            input_ids: Token ID tensor of shape (batch, seq_len).
            kv_caches: Optional list of per-layer KV cache dicts.
            past_length: Sequence offset for positional embeddings.

        Returns:
            Tuple of (logits [batch, seq_len, vocab_size], updated_kv_caches).
        """
        b, s = input_ids.shape
        # Embedding lookup
        tok_emb = self.embed_tokens[input_ids]
        # Positional embedding
        pos_indices = np.arange(past_length, past_length + s)
        pos_emb = self.embed_positions[pos_indices][None, :, :]

        h = tok_emb + pos_emb

        if kv_caches is None:
            kv_caches = [{} for _ in range(self.config.n_layers)]

        updated_caches: List[Dict[str, np.ndarray]] = []
        for layer, cache in zip(self.layers, kv_caches):
            h, new_cache = layer(h, kv_cache=cache)
            updated_caches.append(new_cache if new_cache is not None else {})

        h_norm = self.norm(h)
        logits = self.lm_head(h_norm)
        return logits, updated_caches

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 16,
        temperature: float = 1.0,
        top_k: int = 50,
    ) -> List[int]:
        r"""Autoregressive token generation with KV caching.

        Args:
            prompt_ids: List of integer input prompt token IDs.
            max_new_tokens: Number of tokens to generate.
            temperature: Sampling temperature (>0.0 for stochastic, 0.0 for greedy).
            top_k: Limit sampling to top K candidate logits.

        Returns:
            List of generated token IDs (including prompt).
        """
        tokens = list(prompt_ids)
        input_tensor = np.array([prompt_ids], dtype=np.int32)
        kv_caches = None

        # Initial prompt prefill
        logits, kv_caches = self.forward(input_tensor, kv_caches=kv_caches, past_length=0)
        next_token_logits = logits[0, -1, :]

        for _ in range(max_new_tokens):
            # Sampling logic
            if temperature <= 0.0:
                next_token = int(np.argmax(next_token_logits))
            else:
                scaled_logits = next_token_logits / max(temperature, 1e-5)
                if top_k > 0 and top_k < len(scaled_logits):
                    indices = np.argpartition(scaled_logits, -top_k)[-top_k:]
                    mask = np.ones_like(scaled_logits, dtype=bool)
                    mask[indices] = False
                    scaled_logits[mask] = -1e9

                exp_l = np.exp(scaled_logits - np.max(scaled_logits))
                probs = exp_l / np.sum(exp_l)
                next_token = int(np.random.choice(len(probs), p=probs))

            tokens.append(next_token)

            # Next token autoregressive step (seq_len = 1 with KV cache)
            step_input = np.array([[next_token]], dtype=np.int32)
            logits, kv_caches = self.forward(
                step_input, kv_caches=kv_caches, past_length=len(tokens) - 1
            )
            next_token_logits = logits[0, -1, :]

        return tokens

    def get_model_size_report(self) -> Dict[str, Any]:
        r"""Compute total model parameters and memory footprint across precisions."""
        total_params = 0
        ternary_params = 0
        fp32_params = 0

        # Embeddings
        fp32_params += self.embed_tokens.size + self.embed_positions.size

        # Transformer layers
        for layer in self.layers:
            # Attn: q, k, v, out
            ternary_params += layer.attn.q_proj.weight.size
            ternary_params += layer.attn.k_proj.weight.size
            ternary_params += layer.attn.v_proj.weight.size
            ternary_params += layer.attn.out_proj.weight.size
            fp32_params += layer.attn.norm.weight.size
            # FFN: w_gate, w_up, w_down
            ternary_params += layer.ffn.w_gate.weight.size
            ternary_params += layer.ffn.w_up.weight.size
            ternary_params += layer.ffn.w_down.weight.size
            fp32_params += layer.ffn.norm.weight.size

        fp32_params += self.norm.weight.size
        ternary_params += self.lm_head.weight.size
        total_params = ternary_params + fp32_params

        fp32_bytes = total_params * 4
        fp16_bytes = total_params * 2
        bitnet_2bit_bytes = int(ternary_params * 2 / 8) + (fp32_params * 4)
        bitnet_radix3_bytes = int(np.ceil(ternary_params / 5)) + (fp32_params * 4)

        return {
            "total_parameters": total_params,
            "ternary_parameters": ternary_params,
            "fp32_parameters": fp32_params,
            "ternary_percentage": round((ternary_params / total_params) * 100, 2),
            "memory_footprint_bytes": {
                "standard_fp32": fp32_bytes,
                "standard_fp16": fp16_bytes,
                "bitnet_2bit": bitnet_2bit_bytes,
                "bitnet_radix3": bitnet_radix3_bytes,
            },
            "compression_ratio_vs_fp16": round(fp16_bytes / bitnet_2bit_bytes, 2),
            "compression_ratio_vs_fp32": round(fp32_bytes / bitnet_2bit_bytes, 2),
        }
