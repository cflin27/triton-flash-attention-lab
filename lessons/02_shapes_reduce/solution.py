"""第 02 课 · 练习参考答案。"""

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
def add_bias_kernel(x_ptr, bias_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)  # (BLOCK_N,)
    out = x + b[None, :]  # (BM,BN) + (1,BN) -> 广播
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


def add_bias(x: torch.Tensor, bias: torch.Tensor, block_m: int = 64, block_n: int = 64) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    add_bias_kernel[grid](x, bias, out, m, n, BLOCK_M=block_m, BLOCK_N=block_n)
    return out


@triton.jit
def affine_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    g = tl.load(gamma_ptr + offs_n, mask=offs_n < N, other=0.0)
    b = tl.load(beta_ptr + offs_n, mask=offs_n < N, other=0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], x * g[None, :] + b[None, :], mask=mask)


def affine(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    affine_kernel[grid](x, gamma, beta, out, m, n, BLOCK_M=64, BLOCK_N=64)
    return out


def main() -> None:
    header("第 02 课 · 参考答案", "广播：add_bias / affine")
    c = Checker("02 广播（答案）")

    for shape in [(32, 64), (7, 100), (1, 1)]:
        m, n = shape
        x = torch.randn(m, n, device=DEVICE)
        bias = torch.randn(n, device=DEVICE)
        run_case(c, f"add_bias {shape}", lambda x=x, b=bias: add_bias(x, b), x + bias)

    for shape in [(16, 32), (5, 65)]:
        m, n = shape
        x = torch.randn(m, n, device=DEVICE)
        gamma = torch.randn(n, device=DEVICE)
        beta = torch.randn(n, device=DEVICE)
        run_case(c, f"affine {shape}", lambda x=x, g=gamma, b=beta: affine(x, g, b), x * gamma + beta)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
