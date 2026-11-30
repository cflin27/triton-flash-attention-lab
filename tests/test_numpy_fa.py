"""NumPy 分块版（kernel 的可执行伪代码）必须和参考实现一致。

这一组测试是本机（CPU）唯一能真正验证 FlashAttention 算法的地方：
分块边界、因果 mask、不能整除的 N、在线 softmax 的 rescale。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flash_attn_lab.numpy_fa import flash_attention_blockwise_numpy
from flash_attn_lab.reference import attention_ref


def _np_case(b, h, n, d, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((b, h, n, d), dtype=np.float32)
    k = rng.standard_normal((b, h, n, d), dtype=np.float32)
    v = rng.standard_normal((b, h, n, d), dtype=np.float32)
    return q, k, v


@pytest.mark.parametrize("n", [1, 7, 16, 63, 64, 65, 100, 128, 200])
@pytest.mark.parametrize("causal", [False, True])
def test_matches_torch_reference(n, causal):
    b, h, d = 2, 2, 32
    q, k, v = _np_case(b, h, n, d)

    out, lse = flash_attention_blockwise_numpy(q, k, v, causal=causal, block_m=64, block_n=64)

    q_t, k_t, v_t = (torch.from_numpy(x) for x in (q, k, v))
    out_ref, lse_ref = attention_ref(q_t, k_t, v_t, causal=causal)

    torch.testing.assert_close(torch.from_numpy(out), out_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(torch.from_numpy(lse), lse_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("block_m,block_n", [(16, 16), (16, 32), (32, 16), (32, 64), (64, 32)])
@pytest.mark.parametrize("causal", [False, True])
def test_block_sizes_do_not_change_result(block_m, block_n, causal):
    """分块只是为了省显存/带宽，结果必须与块大小无关。"""
    b, h, n, d = 1, 2, 96, 16
    q, k, v = _np_case(b, h, n, d, seed=1)

    out_a, _ = flash_attention_blockwise_numpy(q, k, v, causal=causal, block_m=block_m, block_n=block_n)
    out_b, _ = flash_attention_blockwise_numpy(q, k, v, causal=causal, block_m=32, block_n=32)
    torch.testing.assert_close(torch.from_numpy(out_a), torch.from_numpy(out_b), atol=1e-5, rtol=1e-4)


def test_numerical_stability_large_logits():
    """放大输入，让 softmax 的 logits 很大；在线 softmax 不能溢出。"""
    b, h, n, d = 1, 1, 64, 16
    q, k, v = _np_case(b, h, n, d, seed=2)
    q *= 20.0

    out, lse = flash_attention_blockwise_numpy(q, k, v, causal=False, block_m=32, block_n=32)
    out_ref, _ = attention_ref(*(torch.from_numpy(x) for x in (q, k, v)))

    assert np.isfinite(out).all() and np.isfinite(lse).all()
    torch.testing.assert_close(torch.from_numpy(out), out_ref, atol=1e-5, rtol=1e-4)
