"""测试辅助：不同精度下的数值容差。"""

from __future__ import annotations

import torch


def tolerance(dtype: torch.dtype) -> dict[str, float]:
    """fp16 用 1e-2（与 triton-ascend 官方样例一致），bf16 放宽到 2e-2。"""
    if dtype == torch.bfloat16:
        return {"atol": 2e-2, "rtol": 2e-2}
    if dtype == torch.float16:
        return {"atol": 1e-2, "rtol": 1e-2}
    return {"atol": 1e-4, "rtol": 1e-4}
