# 昇腾 NPU 上跑 Triton 的约束与踩坑清单

> 目标平台：Atlas 800T/I A2（Ascend 910B 系列）或 Ascend 950 系列 + CANN + `torch_npu` + `triton-ascend`。
> 实测环境之一：Ascend950DT ×8、CANN 9.2.1、driver 25.6.rc3.1、Python 3.11.6。
>
> **实测可用的完整栈（推荐）**：官方 Ascend 容器镜像
> `quay.io/ascend/vllm-omni:nightly-20261127-94c2906-a5`
> → `torch 2.10.0` + `torch_npu 2.10.0.post7` + `triton 3.6.0`（triton-ascend）+ CANN 9.3.0。
> 宿主机裸装 `torch_npu==2.14.0` 在 CANN 9.2.1 / 950 上 `import` 会段错误。
> 容器启动方式见 `scripts/run_in_container.sh`（关键是 `--privileged` + 设备挂载）。
> 大部分约束来自 triton-ascend 官方文档（[迁移指南](https://gitcode.com/Ascend/triton-ascend/blob/master/docs/sources/programming-guide/migration.md)、[API 支持情况](https://gitcode.com/Ascend/triton-ascend/blob/master/docs/sources/python-api/outline.md)），
> 少数来自本项目的实际约定。

## 版本矩阵（最重要的一张表）

| 组件 | 本项目默认 | 说明 |
|---|---|---|
| CANN | 910B: 8.x；950: 9.x（实测 9.2.1） | 必须 `source $ASCEND_HOME_PATH/set_env.sh` |
| Python | 3.10 / 3.11 | triton-ascend 3.2.0 有 cp310/cp311 轮子 |
| torch | **2.14.0** | 必须和 torch_npu **完全同版本** |
| torch_npu | **2.14.0** | PyPI 元数据里写死 `torch==2.14.0.*` |
| triton-ascend | **3.2.0** | 基于 Triton 3.2 API；**不要**再装 PyPI 的 `triton` |

版本对不上时的典型表现：`import torch_npu` 直接段错误或 `undefined symbol`。
检查命令：

```bash
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"
pip list | grep -iE "triton|torch"
```

## 硬件视角：为什么要迁就「块大小」

昇腾 AI Core 里有两类计算单元：

- **Cube**：矩阵乘（对应 `tl.dot`），要求 M/N/K 基本是 **16 的倍数**，吃 fp16/bf16；
- **Vector**：逐元素运算（对应 `tl.exp`、`tl.max`、`tl.where`）。

`tl.dot` 的输入必须转成 fp16/bf16（`p.to(v.dtype)`），累加器保持 fp32（`acc`）。
用 fp32 跑注意力在昇腾上会退化到非 Cube 路径（极慢，甚至直接不支持），
所以 `bench.py` 默认 `--dtype bf16`。
本项目里 `_check_inputs()` 会强制 `BLOCK_M/BLOCK_N % 16 == 0`、`HEAD_DIM` 为 16 的倍数且是 2 的幂。

## 报错对照表

| 报错关键字 | 原因 | 处理 |
|---|---|---|
| `coreDim=xxxx can't be greater than UINT16_MAX` | grid 的 program 数 > 65535 | 加大 `BLOCK_M`（减少 program 数），或 `export TRITON_ALL_BLOCKS_PARALLEL=1` |
| `ub overflow, requires xxxx bits while ... available` | 单个 program 的片上数据超过 UB（~192KB） | 减小 `BLOCK_M/BLOCK_N`；`HEAD_DIM=256` 时尤其要小心（acc 就要 128×256×4 = 128KB） |
| `ModuleNotFoundError: No module named 'acl'` | 没 source CANN 环境 | `source scripts/npu_env.sh` |
| `libascendcl.so: cannot open shared object file` | `LD_LIBRARY_PATH` 没设 | 同上 |
| `IR转换失败 / unsupported op` | 用了 triton-ascend 没实现的 API | 换等价写法；本项目只用 `arange/load/store/dot/trans/where/max/sum/exp/log` 这类基础算子 |
| 结果出现 `nan` | 真用了 `-inf` 做 mask，`-inf - -inf = nan` | 用 `-1e6` 之类的有限负数（本项目已这么做） |
| `Cannot access global variable ... from within @jit'ed function` | kernel 引用了普通模块级常量（Triton 3.6 起报错） | 内联字面量，或写成 `NEG_INF = tl.constexpr(-1.0e6)` |
| 首次运行特别慢（几十秒） | 正在编译 kernel | 正常；设 `TRITON_CACHE_DIR` 让缓存持久化 |
| `torch.npu` 不存在 | `torch_npu` 没 import | 先 `import torch_npu` 再访问 `torch.npu` |

## 关于 grid：一维最稳

昇腾的 program 数和物理 AI Core 数（910B 一般 20 个）没有硬绑定，运行时会把 program 分发到 core 上。
但 **二维/三维 grid 在部分版本上支持不完整**，所以本项目一律用一维 grid：

```python
grid = (num_m_blocks * B * H,)
pid   = tl.program_id(0)
pid_m, pid_bh = pid % NUM_M_BLOCKS, pid // NUM_M_BLOCKS
```

官方 `04-fused-attention.py` 更进一步，用 20 个 program 的 persistent 循环
（`for block_idx in range(pid, NUM_BLOCKS, 20)`）—— 好处是省掉 program 调度开销，
坏处是写起来绕。本项目先用「每 program 一个 Q 块」的直白写法，跑通再谈优化。

## 调试手段

1. **`TRITON_INTERPRET=1` 纯 CPU 解释执行**（不需要 NPU）：
   它会把 kernel 逐条用 NumPy 执行，适合调试**没有动态循环上界**的 kernel
   （比如 `scripts/smoke_add.py`）。
   **但本项目这个 FlashAttention kernel 跑不了**：interpreter 把所有标量参数
   （包括 constexpr）都变成 1 元素张量，`range()` 只接受字面量上界，
   而我们的循环上界是 `min(cdiv((pid_m+1)*BLOCK_M, BLOCK_N), total_blocks)`，
   在设备端才算得出来。所以在本地验证算法要用 `numpy_fa.py`（同一套循环的 NumPy 版），
   在 NPU 上验证 kernel 本身。
2. **精度对照**：`torch_npu.npu_fusion_attention` 是昇腾自带的高性能融合注意力，
   可以当第二个基准（官方样例就是拿它对比的）。本项目的基准是纯 PyTorch 朴素实现，
   更可控、也不需要 CANN op。
3. **性能剖析**：MindStudio 的 `msProf op` / `msSanitizer`（见 triton-ascend 文档），
   能看 UB 使用、流水图、越界访问。
4. **环境自检**：`python scripts/check_env.py`，先确认 NPU 可见、kernel 能跑，
   再看性能。

## 本项目在昇腾上的预期表现

- `HEAD_DIM=64/128`、`BLOCK_M=128`、`BLOCK_N=64`：UB 占用约
  `128×64×2(Q) + 64×64×2(K) + 64×64×2(V) + 128×64×4(acc) ≈ 65KB`，安全。
- `HEAD_DIM=256` 时 `acc` 单项就是 128KB，必须把 `BLOCK_M` 降到 32/64，
  官方样例也是在 `HEAD_DIM>=256` 时对 acc 做切片处理。
- 因果场景计算量减半，但注意 `BLOCK_M/BLOCK_N` 太小时 mask 开销占比上升。
