"""第 04 课 · 练习参考答案。"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from _common import DEVICE, Checker, header, require_triton, run_case  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * K + k_idx[None, :],
            mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + k_idx[:, None] * N + offs_n[None, :],
            mask=(k_idx[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    tl.store(
        c_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def matmul(a: torch.Tensor, b: torch.Tensor, bm: int = 64, bn: int = 64, bk: int = 32) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    matmul_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        a, b, c, m, n, k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk
    )
    return c


@triton.jit
def matmul_bias_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * K + k_idx[None, :],
            mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + k_idx[:, None] * N + offs_n[None, :],
            mask=(k_idx[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)  # (BN,)
    acc = acc + bias[None, :]
    tl.store(
        c_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def matmul_bias(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    matmul_bias_kernel[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
        a, b, bias, c, m, n, k, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32
    )
    return c


def main() -> None:
    header("第 04 课 · 参考答案", "matmul + bias")
    c = Checker("04 matmul（答案）")

    for m, k, n in [(64, 32, 64), (100, 37, 53), (16, 16, 16), (1, 1, 1)]:
        a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
        b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
        ref = (a.float() @ b.float()).to(torch.float16)
        run_case(c, f"matmul {m}x{k} @ {k}x{n}", lambda a=a, b=b: matmul(a, b), ref, atol=1e-2, rtol=1e-2)

    k = 48
    a = torch.randn(80, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(k, 96, device=DEVICE, dtype=torch.float16)
    bias = torch.randn(96, device=DEVICE, dtype=torch.float16)
    ref = ((a.float() @ b.float()) + bias.float()).to(torch.float16)
    run_case(c, "matmul_bias", lambda: matmul_bias(a, b, bias), ref, atol=2e-2, rtol=2e-2)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
