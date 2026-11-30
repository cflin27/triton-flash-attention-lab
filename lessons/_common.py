"""课程公用工具：设备选择、自测打印、计时。

所有练习都 import 它，保证在 CPU / CUDA / 昇腾 NPU 上都能跑（没有 triton 时会自动跳过）。
"""

from __future__ import annotations

import time

import torch

# ---------------------------------------------------------------------------
# triton 是否可用（macOS 上没有）
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    HAS_TRITON = False


def get_device() -> torch.device:
    """优先级：NPU > CUDA > CPU。"""
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return torch.device("npu:0")
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


DEVICE = get_device()


def require_triton() -> None:
    """没有 triton 时友好退出（本机 macOS 的正常情况），不算练习失败。"""
    if HAS_TRITON:
        return
    print("=" * 60)
    print("这台机器没有 triton（macOS 官方不提供轮子）。三种跑法：")
    print()
    print("  1) 本地一条命令送到远程 NPU（推荐，会自动同步代码）：")
    print("       bash scripts/remote.sh python3 lessons/xx_xxx/exercise.py")
    print()
    print("  2) 登录远程机器上跑：")
    print("       source scripts/npu_env.sh")
    print("       python lessons/xx_xxx/exercise.py")
    print()
    print("  3) 第 07 课的 NumPy 版不依赖 triton，可以直接在本机跑：")
    print("       python lessons/07_online_softmax/example.py")
    print("=" * 60)
    raise SystemExit(0)


def sync(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


class Checker:
    """打印 PASS/FAIL 的小工具，练习脚本最后用 summary() 决定退出码。"""

    def __init__(self, title: str) -> None:
        self.title = title
        self.total = 0
        self.passed = 0
        print("=" * 62)
        print(f"自测：{title}")
        print("=" * 62)

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        self.total += 1
        if cond:
            self.passed += 1
            print(f"  [PASS] {name}" + (f"   ({detail})" if detail else ""))
        else:
            print(f"  [FAIL] {name}" + (f"   ({detail})" if detail else ""))
        return cond

    def close(
        self,
        name: str,
        got: torch.Tensor,
        expected: torch.Tensor,
        atol: float = 1e-3,
        rtol: float = 1e-3,
    ) -> bool:
        if got.shape != expected.shape:
            return self.check(name, False, f"shape {tuple(got.shape)} != {tuple(expected.shape)}")
        got_f, exp_f = got.float(), expected.float()
        diff = (got_f - exp_f).abs()
        max_diff = float(diff.max()) if diff.numel() else 0.0
        ok = bool(torch.allclose(got_f, exp_f, atol=atol, rtol=rtol, equal_nan=True))
        return self.check(name, ok, f"max|diff| = {max_diff:.3e}")

    def summary(self) -> bool:
        print("-" * 62)
        print(f"  结果：{self.passed}/{self.total} 通过")
        if self.passed == self.total and self.total > 0:
            print("  ✅ 全部通过，可以进入下一课")
        else:
            print("  ❌ 还有没过的用例，看上面的 FAIL 行")
        print("=" * 62)
        return self.passed == self.total and self.total > 0


def bench(fn, dev: torch.device, warmup: int = 10, iters: int = 50) -> float:
    """返回平均耗时（毫秒）。记得 warmup：第一次调用包含编译时间。"""
    for _ in range(warmup):
        fn()
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(dev)
    return (time.perf_counter() - t0) / iters * 1e3


def header(lesson: str, goal: str) -> None:
    print()
    print(f"### {lesson}")
    print(f"### 目标：{goal}")
    print(f"### 设备：{DEVICE}")
    print()


def run_case(
    c: Checker, name: str, fn, expected: torch.Tensor, atol: float = 1e-3, rtol: float = 1e-3
) -> None:
    """跑一个练习用例：TODO 未完成/抛异常都会变成 FAIL，不会中断整份练习。"""
    try:
        got = fn()
    except NotImplementedError as e:
        c.check(name, False, f"TODO 未完成：{e}")
        return
    except Exception as e:  # noqa: BLE001
        c.check(name, False, f"{type(e).__name__}: {e}")
        return
    if not isinstance(got, torch.Tensor):
        c.check(name, False, f"期望返回 torch.Tensor，实际 {type(got).__name__}")
        return
    c.close(name, got, expected, atol=atol, rtol=rtol)


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """朴素注意力（fp32 计算），当参考实现用。q/k/v: (B,H,N,D)。"""
    import math

    scale = 1.0 / math.sqrt(q.shape[-1])
    s = (q.float() @ k.float().transpose(-2, -1)) * scale
    if causal:
        n = s.shape[-1]
        idx = torch.arange(n, device=s.device)
        s = s.masked_fill(idx[:, None] < idx[None, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    return (p @ v.float()).to(v.dtype)
