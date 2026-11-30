"""参考实现的自检：它自己要是对的，才能拿来当基准。"""

from __future__ import annotations

import math

import pytest
import torch

from flash_attn_lab.reference import attention_ref, attention_sdpa


def _rand(b, h, n, d, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, h, n, d, generator=g, dtype=torch.float32).to(dtype)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", [(1, 1, 16, 16), (2, 3, 64, 32), (1, 2, 100, 64)])
def test_matches_sdpa(shape, causal):
    b, h, n, d = shape
    q, k, v = (_rand(b, h, n, d) for _ in range(3))
    out, _ = attention_ref(q, k, v, causal=causal)
    ref = attention_sdpa(q, k, v, causal=causal)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("causal", [False, True])
def test_lse_matches_logsumexp(causal):
    b, h, n, d = 2, 2, 32, 16
    q, k, v = (_rand(b, h, n, d) for _ in range(3))
    _, lse = attention_ref(q, k, v, causal=causal)

    s = q @ k.transpose(-2, -1) / math.sqrt(d)
    if causal:
        idx = torch.arange(n)
        s = s.masked_fill(idx[:, None] < idx[None, :], torch.finfo(torch.float32).min)
    expect = torch.logsumexp(s, dim=-1)
    torch.testing.assert_close(lse, expect, atol=1e-4, rtol=1e-4)


def test_causal_really_masks_future():
    """改掉未来的 token，因果输出不应该变。"""
    b, h, n, d = 1, 1, 8, 16
    q, k, v = (_rand(b, h, n, d) for _ in range(3))
    out_a, _ = attention_ref(q, k, v, causal=True)

    v2 = v.clone()
    v2[:, :, 5:, :] = 100.0
    out_b, _ = attention_ref(q, k, v2, causal=True)

    # 前 5 个 token 的输入没变，输出必须一模一样
    torch.testing.assert_close(out_a[:, :, :5], out_b[:, :, :5], atol=1e-6, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_close_to_fp32(dtype):
    b, h, n, d = 1, 2, 64, 64
    q, k, v = (_rand(b, h, n, d) for _ in range(3))
    out32, _ = attention_ref(q.float(), k.float(), v.float())
    out16, _ = attention_ref(q.to(dtype), k.to(dtype), v.to(dtype))
    # fp16/bf16 只有 10/8 位尾数，1e-2 量级误差是正常的
    torch.testing.assert_close(out16.float(), out32, atol=1e-2, rtol=1e-2)
