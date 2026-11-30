"""最小 Triton 冒烟测试：向量加法。

到 NPU 机器上先跑这个，确认「Triton 能编译 + 能下发到设备 + 结果正确」，
再去跑 FlashAttention。出错时能立刻定位是工具链问题还是 kernel 问题。

    source scripts/npu_env.sh
    python scripts/smoke_add.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import triton
    import triton.language as tl
except Exception as e:  # noqa: BLE001
    raise SystemExit(f"triton 不可用：{e}\n（macOS 上请到 NPU 服务器跑）") from e

from flash_attn_lab.device import describe_device, get_device, set_device  # noqa: E402


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=mask)


def main() -> int:
    dev = get_device()
    set_device(dev)
    print(f"device = {dev} ({describe_device(dev)})")

    n = 10007  # 故意不用 2 的幂，顺便验证 mask 路径
    block = 1024
    x = torch.randn(n, device=dev, dtype=torch.float32)
    y = torch.randn(n, device=dev, dtype=torch.float32)
    out = torch.empty_like(x)

    grid = (triton.cdiv(n, block),)
    print(f"launch grid={grid}, BLOCK={block}")
    _add_kernel[grid](x, y, out, n, BLOCK=block)

    ref = x + y
    diff = (out - ref).abs().max().item()
    ok = diff == 0.0
    print(f"max|diff| = {diff:.3e}  ->  {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
