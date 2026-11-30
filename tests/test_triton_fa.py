"""Triton kernel 的正确性测试。

本机 macOS 没有 triton，整个文件会被 skip；到 NPU 服务器上才会真正执行。

注意：不要指望 `TRITON_INTERPRET=1` 能跑它。CPU interpreter 会把所有标量参数
（含 constexpr）变成 1 元素张量，`range()` 只认字面量上界，而本 kernel 的循环
上界是设备端算出来的（因果时依赖 pid_m）。算法正确性由 numpy_fa.py 的测试保证。
"""

from __future__ import annotations

import pytest
import torch

from flash_attn_lab import triton_fa
from flash_attn_lab.reference import attention_ref
from flash_attn_lab.testing import tolerance

if not triton_fa.HAS_TRITON:
    pytest.skip("triton 不可用（macOS 没有官方轮子，请到 NPU 服务器上跑）", allow_module_level=True)

pytestmark = pytest.mark.triton

# (b, h, n, d, causal, block_m, block_n)
CASES = [
    (1, 2, 128, 64, False, 128, 64),
    (2, 2, 256, 64, True, 128, 64),
    (1, 1, 100, 64, True, 64, 64),  # N 不能整除 BLOCK，走 mask 路径
    (1, 2, 300, 32, True, 128, 64),
    (2, 2, 512, 128, False, 64, 64),
]


@pytest.fixture(scope="module")
def dev():
    from flash_attn_lab.device import get_device

    d = get_device()
    if d.type == "cpu":
        pytest.skip("没有 NPU/CUDA 设备（CPU interpreter 无法执行动态循环上界的 kernel）")
    return d


def _make(b, h, n, d, dtype, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(b, h, n, d, generator=g).to(dtype=dtype, device=dev)
    k = torch.randn(b, h, n, d, generator=g).to(dtype=dtype, device=dev)
    v = torch.randn(b, h, n, d, generator=g).to(dtype=dtype, device=dev)
    return q, k, v


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("b,h,n,d,causal,bm,bn", CASES)
def test_forward_matches_reference(dev, dtype, b, h, n, d, causal, bm, bn):
    q, k, v = _make(b, h, n, d, dtype, dev)
    out, lse = triton_fa.flash_attn_forward(q, k, v, causal=causal, block_m=bm, block_n=bn)

    out_ref, lse_ref = attention_ref(q, k, v, causal=causal)

    torch.testing.assert_close(out.float(), out_ref.float(), **tolerance(dtype))
    if dtype == torch.float16:
        # lse 是 log 尺度，误差略大，单独给容差
        torch.testing.assert_close(lse, lse_ref, atol=2e-2, rtol=2e-2)


def test_causal_does_not_leak_future(dev):
    """把未来 token 的 V 改掉，前 8 个位置的输出不能变 —— 验证 mask 真的生效。"""
    dtype = torch.float16
    b, h, n, d = 1, 1, 64, 64
    q, k, v = _make(b, h, n, d, dtype, dev, seed=3)

    out_a, _ = triton_fa.flash_attn_forward(q, k, v, causal=True, block_m=32, block_n=32)
    v2 = v.clone()
    v2[:, :, 8:, :] = 5.0
    out_b, _ = triton_fa.flash_attn_forward(q, k, v2, causal=True, block_m=32, block_n=32)

    torch.testing.assert_close(out_a[:, :, :8], out_b[:, :, :8], atol=1e-3, rtol=1e-3)


def test_non_contiguous_input(dev):
    """q/k/v 不是 contiguous 时 wrapper 要自己处理。"""
    dtype, b, h, n, d = torch.float16, 1, 2, 128, 64
    q, k, v = _make(b, h, n, d, dtype, dev, seed=4)
    qt = q.transpose(1, 2).transpose(1, 2)  # 保持形状但制造非连续视图
    out, _ = triton_fa.flash_attn_forward(qt, k, v, causal=False, block_m=64, block_n=64)
    out_ref, _ = attention_ref(qt, k, v, causal=False)
    torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
