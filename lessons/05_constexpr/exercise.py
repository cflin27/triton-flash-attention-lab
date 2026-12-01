"""第 05 课 · 练习：给 matmul 加对齐开关（EVEN_M / EVEN_N / EVEN_K）。

TODO：把三处 load/store 改成「能整除就不传 mask」的写法。

思路：
    a 的 mask 只依赖 (行, K)    -> EVEN_M and EVEN_K 时免 mask
    b 的 mask 只依赖 (K, 列)    -> EVEN_K and EVEN_N 时免 mask
    c 的 mask 只依赖 (行, 列)   -> EVEN_M and EVEN_N 时免 mask

这正是 FlashAttention 里 EVEN_M / EVEN_N 的用法。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from _common import DEVICE, Checker, bench, header, require_triton, run_case  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def matmul_even_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a_ptrs = a_ptr + offs_m[:, None] * K + k_idx[None, :]
        b_ptrs = b_ptr + k_idx[:, None] * N + offs_n[None, :]

        # TODO: EVEN_M and EVEN_K 时用无 mask 的 tl.load，否则用完整 mask
        # a = ...
        if EVEN_M and EVEN_K:
            a=tl.load(a_ptrs)
        else:
            a=tl.load(a_ptrs,mask=(offs_m[:,None]<M)&(k_idx[None,:]<K),other=0.0)

        # TODO: EVEN_K and EVEN_N 时用无 mask 的 tl.load，否则用完整 mask
        # b = ...
        if EVEN_K and EVEN_N:
            b=tl.load(b_ptrs)
        else:
            b=tl.load(b_ptrs,mask=(k_idx[:,None]<K)&(offs_n[None,:]<N),other=0.0)

        acc = tl.dot(a, b, acc)

    # TODO: EVEN_M and EVEN_N 时无 mask 写回，否则带 mask
    if EVEN_M and EVEN_N:
        tl.store(c_ptr+offs_m[:,None]*N+offs_n[None,:],acc.to(c_ptr.dtype.element_ty))
    else:
        tl.store(c_ptr+offs_m[:,None]*N+offs_n[None,:],acc.to(c_ptr.dtype.element_ty),mask=(offs_m[:,None]<M)&(offs_n[None,:]<N))


def matmul_even(
    a: torch.Tensor, b: torch.Tensor, bm: int = 64, bn: int = 64, bk: int = 32, force_masked: bool = False
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    even_m = (m % bm == 0) and not force_masked
    even_n = (n % bn == 0) and not force_masked
    even_k = (k % bk == 0) and not force_masked
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    matmul_even_kernel[grid](
        a, b, c, m, n, k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, EVEN_M=even_m, EVEN_N=even_n, EVEN_K=even_k
    )
    return c


def main() -> None:
    header("第 05 课 · 练习", "matmul + 对齐开关")
    c = Checker("05 对齐开关")

    # 对齐形状：三个开关都应为 True
    a = torch.randn(256, 128, device=DEVICE, dtype=torch.float16)
    b = torch.randn(128, 256, device=DEVICE, dtype=torch.float16)
    ref = (a.float() @ b.float()).to(torch.float16)
    run_case(c, "对齐形状（免 mask）", lambda: matmul_even(a, b, 64, 64, 32), ref, atol=1e-2, rtol=1e-2)
    run_case(
        c,
        "对齐形状（强制 mask）",
        lambda: matmul_even(a, b, 64, 64, 32, force_masked=True),
        ref,
        atol=1e-2,
        rtol=1e-2,
    )

    # 非对齐形状：必须走 mask 路径
    a2 = torch.randn(100, 37, device=DEVICE, dtype=torch.float16)
    b2 = torch.randn(37, 53, device=DEVICE, dtype=torch.float16)
    ref2 = (a2.float() @ b2.float()).to(torch.float16)
    run_case(c, "非对齐形状", lambda: matmul_even(a2, b2, 64, 64, 32), ref2, atol=1e-2, rtol=1e-2)

    # 耗时对比
    t_even = bench(lambda: matmul_even(a, b, 64, 64, 32), DEVICE)
    t_mask = bench(lambda: matmul_even(a, b, 64, 64, 32, force_masked=True), DEVICE)
    print(
        f"\n  256x128x256: 免 mask {t_even:.3f} ms / 强制 mask {t_mask:.3f} ms"
        f"  ({(t_mask - t_even) / t_mask * 100:+.1f}%)"
    )

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
