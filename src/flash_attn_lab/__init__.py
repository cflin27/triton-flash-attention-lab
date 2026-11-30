"""flash_attn_lab —— 用 Triton 手写 FlashAttention，目标 Ascend NPU。

三层实现，从「标准答案」到「真算子」：
    reference.py  : 朴素 PyTorch（O(N^2) 显存），只有 correctness 价值
    numpy_fa.py   : 分块 + 在线 softmax 的 NumPy 版，kernel 的可执行伪代码
    triton_fa.py  : 真正被编译成 NPU/GPU 指令的 Triton kernel
"""

from __future__ import annotations

from .device import device_info, get_device, npu_available, set_device
from .numpy_fa import flash_attention_blockwise_numpy
from .reference import attention_ref, attention_sdpa

__version__ = "0.1.0"

__all__ = [
    "attention_ref",
    "attention_sdpa",
    "device_info",
    "flash_attention_blockwise_numpy",
    "flash_attn",
    "get_device",
    "npu_available",
    "set_device",
]


def flash_attn(*args, **kwargs):
    """统一入口：走 Triton kernel（本地 macOS 会报错，提示去 NPU 上跑）。"""
    from .triton_fa import flash_attn_forward

    return flash_attn_forward(*args, **kwargs)
