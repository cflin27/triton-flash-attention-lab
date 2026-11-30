"""pytest 公共配置。"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

# 允许不安装（仅 src 布局）也能跑测试
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from flash_attn_lab.testing import tolerance  # noqa: E402,F401


@pytest.fixture(scope="session")
def device() -> torch.device:
    from flash_attn_lab.device import get_device

    return get_device()
