"""环境自检：把 Python / torch / torch_npu / triton / CANN / 设备信息一次性打出来。

在 NPU 服务器上第一件事就跑它：
    source scripts/npu_env.sh
    python scripts/check_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flash_attn_lab.device import describe_device, device_info, get_device, npu_available  # noqa: E402


def main() -> int:
    print("=" * 60)
    print("flash_attn_lab 环境自检")
    print("=" * 60)
    info = device_info()
    width = max(len(k) for k in info)
    for k, v in info.items():
        print(f"  {k:<{width}} : {v}")

    print("-" * 60)
    if npu_available():
        import torch
        import torch_npu  # noqa: F401

        cnt = torch.npu.device_count()
        print(f"  NPU 数量      : {cnt}")
        for i in range(cnt):
            print(f"    npu:{i}       : {torch.npu.get_device_name(i)}")
        print(f"  AICore        : {torch.npu.get_device_properties(0).multi_processor_count}")
    else:
        print("  未检测到 NPU（torch_npu 不可用或没有设备）")

    dev = get_device()
    print(f"  默认设备      : {dev} ({describe_device(dev)})")

    # 1) 参考实现自检（纯 torch，任何设备都能跑）
    print("-" * 60)
    import torch

    from flash_attn_lab.reference import attention_ref, attention_sdpa

    q = torch.randn(1, 2, 64, 32, device=dev, dtype=torch.float32)
    out, _ = attention_ref(q, q, q, causal=True)
    try:
        ref = attention_sdpa(q, q, q, causal=True)
        diff = (out - ref).abs().max().item()
        print(f"  [1/2] reference vs SDPA : max|diff| = {diff:.2e}  {'OK' if diff < 1e-5 else 'FAIL'}")
    except Exception as e:  # noqa: BLE001
        print(f"  [1/2] SDPA 不可用（{type(e).__name__}），跳过对照")

    # 2) Triton kernel 自检
    try:
        from flash_attn_lab.triton_fa import HAS_TRITON, flash_attn_forward

        if not HAS_TRITON:
            print("  [2/2] triton 未安装 -> 只能跑参考实现/NumPy 版")
            return 1
        qh = q.to(torch.float16)
        out_t, _ = flash_attn_forward(qh, qh, qh, causal=True, block_m=64, block_n=64)
        ref = attention_ref(qh, qh, qh, causal=True)[0]
        diff = (out_t.float() - ref.float()).abs().max().item()
        ok = diff < 2e-2
        print(f"  [2/2] triton kernel      : max|diff| = {diff:.2e}  {'OK' if ok else 'FAIL'}")
        return 0 if ok else 1
    except Exception as e:  # noqa: BLE001
        print(f"  [2/2] triton kernel 失败 : {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
