"""设备探测：把 CPU / CUDA / Ascend NPU 的差异收口到一处。

本机 macOS 只有 CPU；远程服务器上 `import torch_npu` 之后 torch.device("npu:0") 才可用。
"""

from __future__ import annotations

import os

import torch


def _npu_importable() -> bool:
    """单独探测 torch_npu 是否可 import（不触发 CANN 初始化失败的长堆栈）。"""
    try:
        import torch_npu  # noqa: F401

        return True
    except Exception:  # noqa: BLE001 - CANN 没装时可能抛各种异常
        return False


def npu_available() -> bool:
    if os.environ.get("FA_FORCE_DEVICE", "").lower().startswith("npu"):
        return _npu_importable()
    return _npu_importable() and torch.npu.is_available()


def get_device(prefer: str | None = None) -> torch.device:
    """返回可用设备，优先级：显式 prefer > NPU > CUDA > CPU。"""
    prefer = prefer or os.environ.get("FA_FORCE_DEVICE") or "auto"
    prefer = prefer.lower()

    if prefer.startswith("npu"):
        if not npu_available():
            raise RuntimeError("指定了 npu，但 torch_npu / CANN 不可用")
        return torch.device(prefer if ":" in prefer else "npu:0")
    if prefer.startswith("cuda"):
        return torch.device(prefer if ":" in prefer else "cuda:0")
    if prefer.startswith("cpu"):
        return torch.device("cpu")

    if npu_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def set_device(device: torch.device) -> None:
    """对 NPU 显式 set_device，避免多卡时默认 device 0。"""
    if device.type == "npu" and npu_available():
        torch.npu.set_device(device)


def device_info() -> dict[str, str]:
    info: dict[str, str] = {"torch": torch.__version__, "python": _py_ver()}
    if npu_available():
        info["backend"] = "npu"
        info["device_name"] = torch.npu.get_device_name(0)
        try:
            import torch_npu

            info["torch_npu"] = torch_npu.__version__
        except Exception:  # noqa: BLE001
            pass
        info["cann"] = os.environ.get("ASCEND_HOME_PATH", "<未设置 ASCEND_HOME_PATH>")
    elif torch.cuda.is_available():
        info["backend"] = "cuda"
        info["device_name"] = torch.cuda.get_device_name(0)
    else:
        info["backend"] = "cpu"
        info["device_name"] = "cpu"

    try:
        import triton

        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        info["triton"] = "<未安装：macOS 无官方轮子>"
    try:
        from importlib.metadata import version

        info["triton-ascend"] = version("triton-ascend")
    except Exception:  # noqa: BLE001
        info["triton-ascend"] = "<未安装>"
    return info


def _py_ver() -> str:
    import platform

    return platform.python_version()


def describe_device(device: torch.device) -> str:
    if device.type == "npu":
        return torch.npu.get_device_name(device)
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "cpu"
