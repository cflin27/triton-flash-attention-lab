"""第 04 课 · 例题：分块矩阵乘 C = A @ B。

重点：
  - 2D grid：program_id(0) 负责行块，program_id(1) 负责列块
  - K 方向循环，acc 累加
  - 三处 mask
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from _common import DEVICE, Checker, bench, header, require_triton  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # (BM,)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # (BN,)
    offs_k = tl.arange(0, BLOCK_K)  # (BK,)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * K + k_idx[None, :],
            mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
            other=0.0,
        )# (BM,BK)
        b = tl.load(
            b_ptr + k_idx[:, None] * N + offs_n[None, :],
            mask=(k_idx[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )# (BK,BN)
        acc = tl.dot(a, b, acc)  # 累加

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(c_ptr.dtype.element_ty), mask=out_mask)


def matmul(a: torch.Tensor, b: torch.Tensor, bm: int = 64, bn: int = 64, bk: int = 32) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    matmul_kernel[grid](a, b, c, m, n, k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
    return c


def reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() @ b.float()).to(a.dtype)


def main() -> None:
    header("第 04 课 · 例题", "分块矩阵乘")
    c = Checker("例题自检")

    for m, k, n in [(64, 32, 64), (100, 37, 53), (16, 16, 16)]:
        a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
        out = matmul(a, b)
        c.close(f"A{m}x{k} @ B{k}x{n}", out, reference(a, b), atol=1e-2, rtol=1e-2)

    # 换 block 大小，结果不变
    a = torch.randn(256, 128, device=DEVICE, dtype=torch.float16)
    b = torch.randn(128, 256, device=DEVICE, dtype=torch.float16)
    c.close("换 block=(32,32,64)", matmul(a, b, 32, 32, 64), reference(a, b), atol=1e-2, rtol=1e-2)

    ms = bench(lambda: matmul(a, b), DEVICE)
    flops = 2 * a.shape[0] * a.shape[1] * b.shape[1]
    print(f"\n  256x128x256 fp16 matmul：{ms:.3f} ms  ({flops / ms * 1e-9:.1f} TFLOPS)")

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
