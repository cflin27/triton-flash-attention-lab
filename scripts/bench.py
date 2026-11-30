"""性能对比：Triton FlashAttention vs 朴素 PyTorch vs SDPA。

用法（NPU 上）：
    python scripts/bench.py --sizes 512,1024,2048,4096 --dtype bf16 --causal
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flash_attn_lab.device import describe_device, get_device  # noqa: E402
from flash_attn_lab.reference import attention_ref, attention_sdpa  # noqa: E402
from flash_attn_lab.triton_fa import HAS_TRITON, flash_attn_forward  # noqa: E402


def _sync(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def do_bench(fn, dev: torch.device, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def flops(b: int, h: int, n: int, d: int, causal: bool) -> float:
    f = 4.0 * b * h * n * n * d  # QK^T + PV 各 2*N*N*D
    return f * (0.5 if causal else 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sizes", default="512,1024,2048")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--block-m", type=int, default=128)
    ap.add_argument("--block-n", type=int, default=64)
    ap.add_argument("--no-sdpa", action="store_true")
    args = ap.parse_args()

    dev = get_device(args.device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    print(f"device={dev} ({describe_device(dev)})  dtype={dtype}  causal={args.causal}")
    print(f"{'N':>6} {'impl':>10} {'ms':>9} {'TFLOPS':>8}")

    for n in [int(x) for x in args.sizes.split(",")]:
        b, h, d = args.batch, args.heads, args.head_dim
        q = torch.randn(b, h, n, d, device=dev, dtype=dtype)
        k = torch.randn(b, h, n, d, device=dev, dtype=dtype)
        v = torch.randn(b, h, n, d, device=dev, dtype=dtype)
        f = flops(b, h, n, d, args.causal)

        if HAS_TRITON:
            ms = do_bench(
                lambda q=q, k=k, v=v: flash_attn_forward(
                    q, k, v, causal=args.causal, block_m=args.block_m, block_n=args.block_n
                ),
                dev,
            )
            print(f"{n:>6} {'triton':>10} {ms:>9.3f} {f / ms * 1e-9:>8.1f}")

        if not args.no_sdpa:
            try:
                ms = do_bench(lambda q=q, k=k, v=v: attention_sdpa(q, k, v, causal=args.causal), dev)
                print(f"{n:>6} {'sdpa':>10} {ms:>9.3f} {f / ms * 1e-9:>8.1f}")
            except Exception as e:  # noqa: BLE001
                print(f"{n:>6} {'sdpa':>10}  skipped ({type(e).__name__})")

        if n <= 1024:
            naive_fn = lambda q=q, k=k, v=v: attention_ref(q, k, v, causal=args.causal)  # noqa: E731
            ms = do_bench(naive_fn, dev, warmup=3, iters=10)
            print(f"{n:>6} {'naive':>10} {ms:>9.3f} {f / ms * 1e-9:>8.1f}")
        print()


if __name__ == "__main__":
    main()
