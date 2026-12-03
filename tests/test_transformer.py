"""Unit and Invariance Tests for BitNet Attention and Full Transformer LM."""

from __future__ import annotations
from typing import Optional, Dict
import numpy as np
import pytest
from bitnet_core.attention import BitMultiHeadAttention
from bitnet_core.transformer import (
    BitNetConfig,
    BitFeedForward,
    BitTransformerBlock,
    BitNetForCausalLM,
)


def test_attention_causal_masking():
    """Verify causal attention prevents looking into future sequence tokens."""
    np.random.seed(42)
    attn = BitMultiHeadAttention(d_model=32, n_heads=4)
    x = np.random.randn(1, 5, 32).astype(np.float32)

    out, _ = attn(x, causal=True)
    assert out.shape == (1, 5, 32)

    # Modifying future tokens (token index 4) should NOT change the representation of token 0
    x_mod = x.copy()
    x_mod[:, 4, :] += 50.0
    out_mod, _ = attn(x_mod, causal=True)

    # First token representation must remain strictly identical
    assert np.allclose(out[:, 0, :], out_mod[:, 0, :], atol=1e-5)


def test_attention_kv_cache_consistency():
    """Verify autoregressive single-token step matches parallel full sequence."""
    np.random.seed(1337)
    attn = BitMultiHeadAttention(d_model=32, n_heads=4)
    x_full = np.random.randn(1, 4, 32).astype(np.float32)

    # Parallel full sequence forward
    out_full, _ = attn(x_full, causal=True)

    # Step-by-step with KV cache
    cache: Optional[Dict[str, np.ndarray]] = {}
    out_steps = []
    for i in range(4):
        x_i = x_full[:, i:i+1, :]
        out_i, cache = attn(x_i, kv_cache=cache, causal=True)
        out_steps.append(out_i)

    out_cached = np.concatenate(out_steps, axis=1)
    assert np.allclose(out_full, out_cached, atol=1e-4)


def test_swiglu_feedforward():
    """Verify SwiGLU FFN projections and SiLU activation."""
    ffn = BitFeedForward(d_model=32, d_ff=64)
    x = np.random.randn(2, 6, 32).astype(np.float32)
    out = ffn(x)
    assert out.shape == (2, 6, 32)


def test_causal_lm_forward_and_generation():
    """Verify end-to-end language model logits, generation and parameter report."""
    config = BitNetConfig(
        vocab_size=100,
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
    )
    model = BitNetForCausalLM(config)

    input_ids = np.array([[5, 12, 19, 42], [7, 8, 9, 10]], dtype=np.int32)
    logits, caches = model(input_ids)

    assert logits.shape == (2, 4, 100)
    assert len(caches) == 2

    # Test generation (greedy)
    prompt = [1, 2, 3]
    gen_greedy = model.generate(prompt, max_new_tokens=4, temperature=0.0)
    assert len(gen_greedy) == len(prompt) + 4
    assert gen_greedy[:3] == prompt
    assert all(0 <= tok < 100 for tok in gen_greedy)

    # Test generation (stochastic with top_k)
    gen_stoch = model.generate(prompt, max_new_tokens=4, temperature=0.8, top_k=10)
    assert len(gen_stoch) == len(prompt) + 4

    # Test model size report
    report = model.get_model_size_report()
    assert report["total_parameters"] > 0
    assert report["ternary_parameters"] > 0
    assert report["ternary_percentage"] > 50.0
    assert report["compression_ratio_vs_fp32"] > 3.0
