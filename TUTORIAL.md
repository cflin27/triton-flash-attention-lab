# 从 Triton 到 FlashAttention：手写注意力算子

> 面向 Triton 初学者 · 目标：**不复制粘贴，能自己从零写出一个可运行的 FlashAttention 前向 kernel**
> 配套代码：`src/flash_attn_lab/`（参考答案，建议做完练习再看 `triton_fa.py`）

---

## 目录

- [0. 怎么用这本教材](#0-怎么用这本教材)
- [1. 心智模型：Triton 到底在干什么](#1-心智模型triton-到底在干什么)
- [2. 语言基础（够用就好）](#2-语言基础够用就好)
- [3. 练习一：向量加，把 launch 流程跑通](#3-练习一向量加把-launch-流程跑通)
- [4. 练习二：Softmax，把 tile 归约用熟](#4-练习二softmax把-tile-归约用熟)
- [5. 朴素 Attention：先写对，再写快](#5-朴素-attention先写对再写快)
- [6. 在线 Softmax：FlashAttention 的灵魂](#6-在线-softmaxflashattention-的灵魂)
- [7. 分块 FlashAttention（非因果）](#7-分块-flashattention非因果)
- [8. 因果 mask 与它的性能陷阱](#8-因果-mask-与它的性能陷阱)
- [9. 怎么证明你写对了](#9-怎么证明你写对了)
- [10. 性能：从能跑到跑得快](#10-性能从能跑到跑得快)
- [11. 昇腾 NPU 专题](#11-昇腾-npu-专题)
- [12. 进阶路线](#12-进阶路线)
- [13. 附录：自测题 · 检查清单 · 术语表](#13-附录自测题--检查清单--术语表)

---

## 0. 怎么用这本教材

### 0.1 你需要的背景

| 需要     | 到什么程度                                           |
| -------- | ---------------------------------------------------- |
| PyTorch  | 会写 `x @ y`、`softmax`、`x[:, None]` 广播     |
| 线性代数 | 矩阵乘、转置、softmax 的定义                         |
| CUDA     | **不需要**。Triton 的设计目标就是让你不写 CUDA |
| 硬件     | 知道 GPU/NPU 有"片上高速缓存"和"片外显存"即可        |

### 0.2 学习路径

```
第 1-2 章   读（60 min）      建立 block 级编程的心智模型
第 3 章     写 + 跑（30 min）  向量加：把 launch 跑通
第 4 章     写 + 跑（60 min）  softmax：归约 + mask
第 5 章     写 + 跑（90 min）  朴素 attention：两次 tl.dot
第 6 章     读 + 手推（60 min）在线 softmax 的推导（最关键的一章）
第 7 章     写 + 跑（120 min） 分块 FlashAttention（本教材的核心产出）
第 8 章     写 + 跑（60 min）  因果 mask 与跳过优化
第 9-10 章  读 + 实验（90 min）正确性验证与调优
第 11 章    按需查阅           昇腾 NPU 的坑
```

### 0.3 运行环境

**本机（macOS）**：只能跑第 3、4、6 章的 NumPy 部分和参考实现（Triton 只有 Linux 轮子）。

```bash
make test                 # 40 项：参考实现 + NumPy 分块版
python scripts/check_env.py
```

**远程 NPU 服务器**（昇腾 910B/950 + CANN）：

```bash
# 最省事：在本地 Mac 上一条命令，自动同步到远程 NPU 容器执行
bash scripts/remote.sh python3 lessons/01_kernel_basics/example.py

# 或者在远程机器上起容器（镜像自带对齐好的 torch/torch_npu/triton）
bash scripts/run_in_container.sh python3 lessons/run_all.py

# 或裸机（自己装好 torch_npu + triton-ascend）
cd ~/fa-lab                       # 代码所在目录
source scripts/npu_env.sh         # CANN 环境变量 + venv + PYTHONPATH
python scripts/check_env.py       # 自检：NPU 可见、triton 版本、kernel 冒烟
python scripts/smoke_add.py       # 第 3 章：向量加
pytest tests/test_triton_fa.py -v # 参考答案的正确性
python scripts/bench.py --causal  # 性能
```

练习时在 `playground/` 下建文件，用 `bash scripts/remote.sh python3 playground/xxx.py` 直接在本地跑远程。

### 0.4 学习法：**读 → 抄 → 改 → 测**

1. **读**：理解这段代码在算什么，不要先看答案；
2. **抄**：把示例敲进 `playground/` 下的文件，跑通；
3. **改**：改 block 大小、改 mask、改 dtype，看结果怎么变；
4. **测**：永远和 PyTorch 参考实现对比数值（第 9 章有模板）。

> ⚠️ 本仓库 `src/flash_attn_lab/triton_fa.py` 是完整答案。**第 7 章之前别看它**，
> 否则你会失去"自己推导出循环边界和 mask"的机会——而那恰恰是唯一有难度的地方。

---

## 1. 心智模型：Triton 到底在干什么

### 1.1 一句话

**Triton 让你用 Python 描述"一个 block 上的张量运算"，编译器负责把它变成 GPU/NPU 上成千上万个线程的执行。**

### 1.2 和 CUDA 的对比

| 维度           | CUDA                                          | Triton                                                 |
| -------------- | --------------------------------------------- | ------------------------------------------------------ |
| 你写的并行单元 | 一个 thread（或一个 warp 的 lane）            | 一个 **program instance**（处理一个 tile/block） |
| 内存层次       | 手动 `__shared__`、手动 `__syncthreads()` | 不用管；编译器自动分配片上内存、自动同步               |
| 向量化         | 手写 `float4` / 手算 index                  | `tl.load` 一个 tile，编译器自动向量化                |
| 矩阵乘         | 手写 MMA / 调 CUTLASS                         | `tl.dot(a, b)`                                       |
| 适合           | 极致榨干硬件、特殊指令                        | 80% 的算子，开发效率高一个数量级                       |

### 1.3 三个必须建立的直觉

**直觉一：你操作的是"张量块"，不是"标量"。**

```python
offs = tl.arange(0, 128)          # shape (128,)  —— 一个长度 128 的块
x = tl.load(ptr + offs)           # 一次读 128 个数（编译器会向量化成几条指令）
```

在 CUDA 里这需要 `if (tid < 128) x[tid] = ...`；在 Triton 里 128 个元素**同时**被读入，
后续所有运算都是这 128 个元素一起算。

**直觉二：grid 决定"这个 kernel 有多少个并发实例"。**

```python
kernel[(M, N)](...)      # 启动 M*N 个 program instance
pid = tl.program_id(0)   # 每个实例拿到自己的编号
```

每个 program 内部是**串行**的（一个 for 循环就是顺序执行），
program 之间是**并行**的、互相看不见对方的数据（除非用 `tl.atomic_*`）。

**直觉三：片上内存是稀缺资源，这是所有分块设计的根源。**

GPU 的 shared memory / SRAM 每个 SM 约 100–228 KB，昇腾每个 AI Core 的 UB 约 192 KB。
你要同时放：Q 块、K 块、V 块、P 块、输出累加器。**块开太大就会溢出**（第 11 章的 `ub overflow`）。
FlashAttention 的一切设计，都是围绕"如何用有限的片上空间，流式地算完整个注意力"。

### 1.4 编译流程（知道有这回事就行）

```
kernel 的 Python 源码
   │  Triton 前端（AST → IR）
   ▼
TTIR  ──►  TTGIR（带上 layout / 片上内存布局）
   │
   ▼
LLVM IR  ──►  PTX / SASS    （NVIDIA）
          └─►  NPU IR → 昇腾二进制（triton-ascend）
```

这解释了两件事：

- **为什么第一次跑特别慢**：正在编译并缓存（第二次命中缓存）；
- **为什么 `constexpr` 很重要**：它是编译期常量，编译器能据此决定 tile 形状、展开循环。

### 1.5 本章自测

1. 一个 grid 为 `(4, 3)` 的 kernel 会启动多少个 program？每个 program 怎么知道自己是哪个？12; 通过tl.program_id
2. 为什么 Triton 里没有 `__syncthreads()`？基于一个block而非thread
3. 你的 tile 大小从 64 改到 256，最可能先撞上什么限制？ubo

---

## 2. 语言基础（够用就好）

这一章不是 API 大全，只覆盖写 FlashAttention 需要的部分。每节都有可运行的最小例子。

### 2.1 kernel 的定义与启动

```python
import torch, triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=mask)

n = 1024
x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
out = torch.empty_like(x)
grid = (triton.cdiv(n, 1024),)
add_kernel[grid](x, y, out, n, BLOCK=1024)
```

要点：

- `@triton.jit` 装饰的函数**不会被 Python 直接调用**，`kernel[grid](...)` 是在"发射"它；
- 传 `torch.Tensor` 时，Triton 自动取 `data_ptr` 和 dtype；也可以传 `.data_ptr() + 偏移`；
- 标量参数（`n_elements`）是**运行时值**；`tl.constexpr` 参数是**编译期常量**，每个不同取值都编译一份。

### 2.2 形状与广播

```python
rows = tl.arange(0, BLOCK_M)          # (BLOCK_M,)
cols = tl.arange(0, BLOCK_N)          # (BLOCK_N,)

rows[:, None]                          # (BLOCK_M, 1)
cols[None, :]                          # (1, BLOCK_N)
rows[:, None] * stride + cols[None, :] # (BLOCK_M, BLOCK_N) —— 广播
```

规则和 PyTorch/NumPy 一样。**形状思维是 Triton 的核心**：写每一行都要问自己"现在是几维、每一维是什么"。

常用构造：

| 写法                                        | 含义                                            |
| ------------------------------------------- | ----------------------------------------------- |
| `tl.zeros([M, N], dtype=tl.float32)`      | 全 0                                            |
| `tl.full([M], float("-inf"), tl.float32)` | 全 -inf                                         |
| `tl.arange(0, N)`                         | `[0, 1, ..., N-1]`，**N 必须是 2 的幂** |

### 2.3 指针与访存

Triton 没有"张量对象"，只有**基址指针 + 偏移**：

```python
# Q: (B, H, N, D) 连续张量
q_ptrs = Q + b * stride_qb + h * stride_qh + row * stride_qm + d * stride_qd
q = tl.load(q_ptrs, mask=..., other=0.0)
```

`tl.load` / `tl.store` 的参数：

| 参数                | 作用                                     |
| ------------------- | ---------------------------------------- |
| `mask=`           | 布尔张量，False 的位置不访问（防越界）   |
| `other=`          | mask 为 False 时填入的值（常用 `0.0`） |
| `cache_modifier=` | `".cg"` / `".ca"` 等，进阶优化用的   |

**为什么必须显式传 stride？** 因为 Triton 的 kernel 只拿到裸指针，不知道张量形状。
这也是为什么大部分 kernel 要求输入 `contiguous()`——非连续张量的 stride 会很怪，性能差。

### 2.4 mask 的两种用途

1. **防越界**：`mask = offs < N`，最后一块通常不满；
2. **做逻辑屏蔽**：因果注意力里把"未来的列"屏蔽掉。

```python
# 整块越界
mask = cols < N
# 三角 mask（第 i 行只能看 j <= i）
mask = rows[:, None] >= cols[None, :]
```

**关键技巧**：不要让被屏蔽的位置参与 softmax 的最大值/求和。
常规做法是填一个"足够负的常数"：

```python
qk = tl.where(rows[:, None] >= cols[None, :], qk, -1.0e6)
```

> 为什么不填 `-inf`？见 2.9 节，这是新手最常见的 nan 来源。

### 2.5 归约

```python
m = tl.max(qk, 1)        # 沿第 1 维（列方向）取最大 → (BLOCK_M,)
s = tl.sum(p, 1)         # 行求和 → (BLOCK_M,)
```

第二个参数是 **axis**：`1` 表示"把这一维压掉"。`tl.max(x, 0)` 则是沿行方向压掉。
归约结果是降了一维的块，配合 `[:, None]` 就能广播回去。

### 2.6 `tl.dot`：整个算子的算力来源

```python
acc = tl.dot(a, b)            # (M,K) @ (K,N) → (M,N)
acc = tl.dot(a, b, acc)       # 累加形式：acc += a @ b，省一次读写
```

对应硬件：NVIDIA 的 Tensor Core / 昇腾的 **Cube 单元**。约束（很重要）：

| 约束           | NVIDIA                     | 昇腾                     |
| -------------- | -------------------------- | ------------------------ |
| M、N、K 最小值 | 16                         | 16                       |
| 对齐           | 建议 16 的倍数             | **必须 16 的倍数** |
| 输入 dtype     | fp16/bf16（也可 tf32/fp8） | **只能 fp16/bf16** |
| 累加 dtype     | fp32                       | fp32                     |

所以你会看到所有 FlashAttention 实现里都有 `p.to(v.dtype)`：
softmax 的权重是 fp32 算出来的，进 `tl.dot` 前必须转回 fp16/bf16。

### 2.7 constexpr：编译期 vs 运行时

```python
@triton.jit
def k(x_ptr, n, BLOCK: tl.constexpr, CAUSAL: tl.constexpr):
    ...
```

| 类型       | 何时确定 | 影响                                                           |
| ---------- | -------- | -------------------------------------------------------------- |
| `n`      | 运行时   | 一份二进制，任意 n 都能跑                                      |
| `BLOCK`  | 编译期   | 每个取值编译一份；编译器能据此展开循环、规划片上内存           |
| `CAUSAL` | 编译期   | 可以写 `if CAUSAL:` 做**静态分支**，不会生成运行时判断 |

经验法则：**形状相关的参数用 constexpr，数据相关的用运行时**。
但注意：序列长度 `N_CTX` 如果做成 constexpr，换序列长度就要重新编译（几十秒）。
Triton 官方 tutorial 里的 FlashAttention 把 `N_CTX` 做成了 constexpr，
本仓库的实现选择了运行时（一个二进制吃所有长度），两种都行，知道代价即可。

### 2.8 控制流

```python
if CAUSAL:                      # constexpr 条件 → 编译期决定要不要这段代码
    qk = tl.where(...)

for i in range(0, n_blocks):    # 运行时上界 → 生成真正的循环
    ...

for i in tl.static_range(0, 4): # 编译期展开（要求上界是 constexpr）
    ...
```

新手常见困惑：**`for` 的循环变量是"标量"，但循环体里操作的是"块"**。
循环次数是串行的；每次迭代处理的 tile 是并行的。

### 2.9 数值细节：`-inf` 的坑

这是新手写 FlashAttention 最容易踩的坑，单独讲。

考虑一行全被 mask 的情况（比如最后一块全是未来的 token）：

```python
qk = tl.where(mask, qk, float("-inf"))
m  = tl.max(qk, 1)              # m = -inf
p  = tl.exp(qk - m[:, None])    # -inf - (-inf) = nan  ← 整行污染
```

两个解决办法：

1. **用大负数代替**：`-1.0e6`。`exp(-1e6 - m) = 0`，行为正确，且全程有限；
2. 或者对 `m` 做保护：`m = tl.maximum(m, -1e30)`。

本教材统一用 `-1.0e6`。另外，`m_i` 的初值可以是 `-inf`（第一次迭代 `exp(-inf - m_new)` 里
`m_new` 是有限的，结果是 0，没问题）——只要保证**每行至少有一个有限值**。

还有两个小点：

- **`exp` vs `exp2`**：`exp2(x * log2(e))` 比 `exp(x)` 少一次乘法，硬件上是同一条指令，
  但需要自己乘 `1.44269504`。本教材用 `tl.exp` 保持可读性，性能章节再提。
- **累加用 fp32**：`acc`、`l_i`、`m_i` 都必须是 fp32，fp16 累加会掉精度。

### 2.10 调试与验证

| 手段                         | 用法                                       | 局限                                                |
| ---------------------------- | ------------------------------------------ | --------------------------------------------------- |
| 数值对照                     | 和 PyTorch 参考实现 `assert_close`       | 最可靠，必做                                        |
| 打印                         | kernel 里 `print(x)`（interpreter 模式） | 慢，且只在 interpreter 下有输出                     |
| `TRITON_INTERPRET=1`       | 用 NumPy 逐条解释执行 kernel               | **不支持动态循环上界**，FlashAttention 跑不了 |
| 编译缓存                     | `TRITON_CACHE_DIR=...`                   | 排查"是不是没重新编译"                              |
| `nvidia-smi` / `npu-smi` | 看 kernel 有没有真的在跑                   | 只能看占用                                          |

> **本教材推荐的调试顺序**：先用 NumPy 写一遍算法（第 6 章会这么做），
> 确认数学对了，再翻译成 Triton。这样 bug 只会出在"Triton 用法"，不会出在"数学"。

### 2.11 本章自测

1. `tl.arange(0, 100)` 能跑吗？为什么？
2. `tl.load(ptr, mask=m, other=0.0)` 中 `other` 不写会怎样？
3. `tl.dot(a, b)` 的 a 是 fp32 会怎样？
4. 为什么 `for` 循环里不能直接 `acc += ...` 一个 Python 标量？

---

## 3. 练习一：向量加，把 launch 流程跑通

目标：确认环境、grid、mask、`tl.load/store` 都工作。代码见 `scripts/smoke_add.py`。

**你要做的**：

1. 跑通它，看到 `max|diff| = 0.000e+00`；
2. 把 `BLOCK` 从 1024 改成 64，观察 grid 数量变化（打印 `triton.cdiv(n, BLOCK)`）；
3. 把 `n` 改成 10007（非 2 的幂），确认 mask 路径正确；
4. 思考：如果 `n = 10^9`，grid 会是多少？有没有上限？（提示：第 11 章的 coreDim）

---

## 4. 练习二：Softmax，把 tile 归约用熟

注意力 = softmax + 两次矩阵乘。softmax 是理解"行归约"的最佳热身。

### 4.1 一行的 softmax

$$
\mathrm{softmax}(x)_j = \frac{e^{x_j}}{\sum_k e^{x_k}}
= \frac{e^{x_j - m}}{\sum_k e^{x_k - m}},\quad m = \max_k x_k
$$

减最大值是为了数值稳定（$e^{1000}$ 会溢出成 inf）。这一步在 FlashAttention 里会演变成"在线"版本。

### 4.2 Triton 版本（每个 program 处理一行）

```python
@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    # 越界的位置填 -inf，这样它们不会影响 max，exp 之后也是 0
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))

    m = tl.max(x, 0)              # 标量（0 维块）
    e = tl.exp(x - m)             # 被 mask 的位置：exp(-inf - m) = 0
    s = tl.sum(e, 0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)
```

启动：`softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK=triton.next_power_of_2(n_cols))`

### 4.3 练习

1. 和 `torch.softmax(x, -1)` 对比，要求 `atol=1e-5`；
2. 把它改成 **log-softmax**（提示：`x - m - log(s)`）；
3. 加一个"整行都是 -inf"的用例，看会不会出 nan（提示：2.9 节）；
4. 进阶：如果一行有 8192 个元素，`BLOCK=8192` 放得下吗？放不下的话怎么分块？
   （这就是 FlashAttention 要解决的问题，但 softmax 的分块更简单：两遍扫描，第一遍求 max 和 sum，第二遍归一化。）

### 4.4 这一章教会你什么

- 行归约：`tl.max(x, axis)` → 标量 → 广播回去
- mask 的"填 -inf"技巧
- 但**没有**教你：当一行装不进一个 block 时怎么办 → 第 6 章的在线 softmax

---

## 5. 朴素 Attention：先写对，再写快

### 5.1 数学

$$
O = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V,\qquad
Q,K,V\in\mathbb{R}^{N\times d},\ O\in\mathbb{R}^{N\times d}
$$

三个步骤：

1. $S = QK^\top/\sqrt d$：$(N,N)$，两个矩阵乘里的第一个；
2. $P = \mathrm{softmax}(S)$ 按行；
3. $O = PV$：第二个矩阵乘。

**问题**：$S$ 是 $N\times N$。$N=8192, d=64$，单头 fp16 就要 128 MB，而且写完就没用了。

### 5.2 v0：把整行序列塞进一个 block

先不管显存，用一个 program 处理 `BLOCK_M` 行，并且把**整个 N** 当成列方向的 block（要求 N ≤ 128 左右）：

```python
@triton.jit
def attn_v0(Q, K, V, Out, N, sm_scale,
            D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # (BLOCK_M,)
    offs_n = tl.arange(0, BLOCK_N)                     # (BLOCK_N,) ≥ N
    offs_d = tl.arange(0, D)

    q = tl.load(Q + offs_m[:, None] * D + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)          # (BM, D)
    k = tl.load(K + offs_n[:, None] * D + offs_d[None, :],
                mask=offs_n[:, None] < N, other=0.0)          # (BN, D)
    v = tl.load(V + offs_n[:, None] * D + offs_d[None, :],
                mask=offs_n[:, None] < N, other=0.0)

    qk = tl.dot(q, tl.trans(k)) * sm_scale                    # (BM, BN)
    qk = tl.where(offs_n[None, :] < N, qk, -1.0e6)            # 越界列屏蔽

    m = tl.max(qk, 1)                                         # (BM,)
    p = tl.exp(qk - m[:, None])
    p = tl.where(offs_n[None, :] < N, p, 0.0)                 # 显式清零
    l = tl.sum(p, 1)                                          # (BM,)
    acc = tl.dot(p.to(v.dtype), v)                             # (BM, D)
    out = acc / l[:, None]

    tl.store(Out + offs_m[:, None] * D + offs_d[None, :],
             out.to(Out.dtype.element_ty), mask=offs_m[:, None] < N)
```

### 5.3 为什么它是"错的方向"

| 问题                                  | 后果                                               |
| ------------------------------------- | -------------------------------------------------- |
| `BLOCK_N` 必须 ≥ N                 | N=8192 时一个 block 要 8192 列，SRAM/UB 根本放不下 |
| 中间结果 `qk`/`p` 是 `BM × BN` | 占满片上空间，块开不大，算力用不满                 |
| 没有复用 K/V                          | 每个 Q 块都要把整个 K、V 重新读一遍                |

但 v0 很有价值：**它把 attention 的数学完整地跑通了**，而且只有 30 行。
后面所有的优化，都是"把 `BN` 从 N 缩小到 128，然后用循环 + 在线 softmax 补回来"。

### 5.4 练习

1. 跑通 v0，和 `attention_ref` 对比（见第 9 章）；
2. 加因果 mask：`qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1e6)`；
3. 把 `BLOCK_M` 从 16 改到 128，测时间，解释为什么变大更快（提示：访存/计算比）。

---

## 6. 在线 Softmax：FlashAttention 的灵魂

这一章是全书最重要的推导。**请拿纸笔跟着推一遍。**

### 6.1 问题

分块之后，我们沿序列方向一块一块地扫 K/V。扫到第 j 块时，**还不知道后面会不会出现更大的 $s$**，
所以没法直接算 $\sum e^{s_k - m}$——因为 $m$ 还没定下来。

### 6.2 解法：维护状态，发现更大的最大值就回头修正

先看定义。对某一行，假设已经处理完前 $j$ 块，记：

$$
m^{(j)} = \max_{t\le j} s_t,\qquad
\ell^{(j)} = \sum_{t\le j} e^{s_t - m^{(j)}},\qquad
a^{(j)} = \sum_{t\le j} e^{s_t - m^{(j)}}\, v_t
$$

这三者合起来就"代表"了前 $j$ 块的贡献：最终输出是 $a^{(j)}/\ell^{(j)}$。

现在来了新的一块（下标集合 $\mathcal{B}$）：

**第一步，算新的最大值：**

$$
m_{\text{new}} = \max\left(m^{(j)},\ \max_{t\in\mathcal{B}} s_t\right)
$$

**第二步，算修正系数：**

$$
\alpha = e^{\,m^{(j)} - m_{\text{new}}} \le 1
$$

**第三步，把旧状态"换算"到新基准上，再加上新块：**

$$
\ell_{\text{new}} = \alpha\,\ell^{(j)} + \sum_{t\in\mathcal{B}} e^{s_t - m_{\text{new}}}
$$

$$
a_{\text{new}} = \alpha\,a^{(j)} + \sum_{t\in\mathcal{B}} e^{s_t - m_{\text{new}}}\, v_t
$$

**为什么成立？** softmax 对整行的常数缩放不敏感。旧状态是以 $m^{(j)}$ 为基准的，
乘以 $\alpha = e^{m^{(j)}-m_{\text{new}}}$ 之后，就等价于"以 $m_{\text{new}}$ 为基准"了。
因为 $m$ 单调不减，$\alpha \le 1$，不会溢出；而新块减的是 $m_{\text{new}}$，指数项 $\le 1$。

### 6.3 一个数字例子

设某行两块分数：第一块 $s = [1, 2]$，第二块 $s = [3]$。

| 步骤                         | $m$       | $\ell$                                           | $a$                  |
| ---------------------------- | ----------- | -------------------------------------------------- | ---------------------- |
| 初始                         | $-\infty$ | 0                                                  | 0                      |
| 第一块                       | 2           | $e^{-1}+e^{0} = 1.368$                           | $1.368\cdot\bar v_1$ |
| 第二块：$m_{\text{new}}=3$ | 3           | $\alpha \cdot 1.368 + e^{0} = 0.503 + 1 = 1.503$ | ...                    |

最终 $\ell = 1.503 = e^{1-3}+e^{2-3}+e^{3-3} = 0.135+0.368+1$ ✓。

### 6.4 对应的六行代码（这就是全部）

```python
m_new = tl.maximum(m_i, tl.max(qk, 1))     # 合并最大值
qk    = qk - m_new[:, None]                # 新块减新最大值
p     = tl.exp(qk)                         # 新块的未归一化权重
alpha = tl.exp(m_i - m_new)                # 旧状态的修正系数
l_i   = l_i * alpha + tl.sum(p, 1)         # 更新分母
acc   = acc * alpha[:, None]               # 旧的输出累加器同步缩放
acc   = tl.dot(p.to(v.dtype), v, acc)      # 累加新块的 P @ V
m_i   = m_new
```

**把这八行背下来。** FlashAttention 前向的核心就是它们，剩下的都是"怎么把数据搬进搬出"。

### 6.5 NumPy 版：先在 CPU 上验证你的推导

不要一上来就写 Triton。先用 NumPy 把循环写出来，跑通、对比、确认梯度……不对，确认数值。
（仓库里的 `numpy_fa.py` 就是这个，建议先自己写一遍再对照。）

```python
def flash_attn_numpy(q, k, v, causal=False, block_m=64, block_n=64):
    scale = 1.0 / np.sqrt(q.shape[-1])
    out = np.zeros_like(q, dtype=np.float32)
    for i0 in range(0, N, block_m):
        m_i = np.full((bm,), -np.inf, np.float32)
        l_i = np.zeros((bm,), np.float32)
        acc = np.zeros((bm, d), np.float32)
        for j0 in range(0, hi, block_n):          # hi：因果时只到对角
            qk = q_blk @ k_blk.T * scale
            # ... 6.4 的八行，把 tl.* 换成 np.*
        out[i0:i1] = acc / l_i[:, None]
    return out
```

### 6.6 练习

1. 手推 6.3 的例子的完整 $\ell$ 和 $a$；
2. 写成 NumPy 版，和朴素 attention 对比，误差应 < 1e-5；
3. **故意把 `alpha` 去掉**（不缩放旧状态），看结果错成什么样，理解它为什么必需；
4. 如果 `m_i` 初值不是 `-inf` 而是 0，会怎样？（提示：分数全是负数时）

---

## 7. 分块 FlashAttention（非因果）

现在把 v0 的"整行一个 block"换成"循环扫 K/V 块"。

### 7.1 结构

```
program (pid_m) 负责 Q 的第 pid_m 块（BLOCK_M 行）
│
├─ 加载 Q 块（整个前向都留在片上）
├─ 初始化 m_i = -inf, l_i = 0, acc = 0
│
├─ for 每个 K/V 块 (start_n = 0, BLOCK_N, 2*BLOCK_N, ...):
│     ├─ 加载 K 块、V 块
│     ├─ qk = Q_blk @ K_blk^T * scale        ← 第一个 tl.dot
│     ├─ 在线 softmax 的八行                  ← 6.4
│     └─ acc += P_blk @ V_blk                ← 第二个 tl.dot
│
├─ out = acc / l_i
└─ 写回 O
```

### 7.2 第一块拼图：加载 Q

```python
pid_m = tl.program_id(0)          # 先假设 grid 是 (num_m_blocks * B * H,)
pid_bh = tl.program_id(1)         # 或者自己用 % / // 拆，见 7.5

offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
offs_d = tl.arange(0, HEAD_DIM)

q_ptrs = Q + pid_bh * stride_qbh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)   # 最后一块可能不满
```

**练习**：`q` 的 shape 是什么？`mask` 的 shape 是什么？

### 7.3 第二块拼图：循环体

```python
for start_n in range(0, total_n, BLOCK_N):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    col_ok = offs_n < N_CTX

    k = tl.load(K + pid_bh * stride_kbh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=col_ok[:, None], other=0.0)
    v = tl.load(V + ..., mask=col_ok[:, None], other=0.0)

    qk = tl.dot(q, tl.trans(k)) * sm_scale          # (BM, BN)
    qk = tl.where(col_ok[None, :], qk, -1.0e6)      # 尾块越界列

    # ↓↓↓ 6.4 的八行，原样搬过来 ↓↓↓
```

**常见错误**：忘了给越界的 K 列做 mask。`k` 里那些 `0.0` 会算出 `qk=0`，
softmax 会把它当成"分数为 0 的真实 token"，结果悄悄错掉（不报错，只是数值不对）。

### 7.4 第三块拼图：收尾

```python
lse = m_i + tl.log(l_i)            # 顺便存下来，反向传播要用
out = acc / l_i[:, None]

tl.store(Out + ..., out.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)
```

### 7.5 第四块拼图：stride 与 (B,H) 折叠

两种写法：

**A. 二维 grid**（最直观）：

```python
grid = (num_m_blocks, B * H)
pid_m = tl.program_id(0)
pid_bh = tl.program_id(1)
```

**B. 一维 grid**（昇腾上更稳，见第 11 章）：

```python
grid = (num_m_blocks * B * H,)
pid = tl.program_id(0)
pid_m = pid % NUM_M_BLOCKS
pid_bh = pid // NUM_M_BLOCKS
```

把 `(B, H)` 折叠成一个维度 `BH`，kernel 只需要处理 `(BH, N, D)` 的 3D 张量，
stride 就是 `(N*D, D, 1)`——少一层循环，也少一次乘法。

**练习**：为什么 `pid_m = pid % NUM_M_BLOCKS` 而不是 `pid // NUM_M_BLOCKS`？
两种都试一下，看哪个访存更连续（提示：相邻 program 处理相邻的 Q 块，K/V 的访问模式是否相同）。

### 7.6 组装练习（本章的核心产出）

把上面四块拼成一个完整的 kernel。**先自己写，卡住了再看检查清单：**

- [ ] 每个 program 只处理**一个** Q 块和一个 (b,h)
- [ ] `m_i`、`l_i`、`acc` 的 shape 分别是 `(BLOCK_M,)`、`(BLOCK_M,)`、`(BLOCK_M, HEAD_DIM)`
- [ ] 循环里 `qk` 的 shape 是 `(BLOCK_M, BLOCK_N)`
- [ ] 两个 `tl.dot` 的 shape 能对上：`(BM,D)@(D,BN)` 和 `(BM,BN)@(BN,D)`
- [ ] `p` 进 `tl.dot` 前转成了 `v.dtype`
- [ ] 越界行/列都 mask 了（`N` 不能整除时）
- [ ] 最后除的是 `l_i` 不是 `l_i + 1e-6`（不需要 epsilon，`l_i > 0`）
- [ ] 写回时 `Out` 的 dtype 和输入一致

### 7.7 跑通判据

```python
out, lse = my_flash_attn(q, k, v, causal=False)
ref, _ = attention_ref(q, k, v, causal=False)      # fp32 参考实现
torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
```

fp16 输入下 `1e-2` 是合理容差（官方昇腾样例也是这个量级）。fp32 输入应该能到 `1e-4`。

---

## 8. 因果 mask 与它的性能陷阱

### 8.1 数学

第 $i$ 个 token 只能看 $j \le i$，所以 $S$ 只用下三角。分块之后，Q 块和 K/V 块的关系分三类：

```
        K/V 块 →
      ┌─────┬─────┬─────┬─────┐
Q 块  │ 全算 │ 全算 │ 半算 │ 全跳 │
  ↓   │     │     │(mask)│(没用)│
      └─────┴─────┴─────┴─────┘
```

- 左侧块：整块 $j \le i$ 成立，**不需要 mask**；
- 对角块：部分成立，需要 mask；
- 右侧块：整块 $j > i$，**算出来也是 0，纯浪费**。

### 8.2 写 mask

```python
qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e6)
```

`offs_m` 是全局行号，`offs_n` 是全局列号，广播成 `(BLOCK_M, BLOCK_N)` 的布尔矩阵。

### 8.3 跳过右侧块（性能关键）

只把循环上界收缩到"本 Q 块的对角线所在块"：

```python
total_blocks = tl.cdiv(N_CTX, BLOCK_N)
n_blocks = tl.minimum(tl.cdiv((pid_m + 1) * BLOCK_M, BLOCK_N), total_blocks)
for bn in range(0, n_blocks):
    ...
```

计算量近似减半。注意这是**运行时上界**（依赖 `pid_m`），Triton 支持，
但这也意味着 CPU interpreter 跑不了（它只认字面量循环上界）。

### 8.4 为什么不能省掉 mask

有人想："既然右侧块被跳过了，对角块以下都是有效数据，那就不需要 mask 了吧？"
错。对角块内部仍有 $j > i$ 的元素，**必须 mask**。

### 8.5 练习

1. 加上因果 mask，和 `attention_ref(causal=True)` 对比；
2. 加上跳过逻辑，用 `bench.py` 对比因果/非因果的耗时，验证"减半"；
3. 做一个测试：把第 8 个 token 之后的 V 全改成 5.0，验证前 8 个输出不变（这才是
   "因果"的真正判据，数值对比可能因为误差掩盖 bug）。

---

## 9. 怎么证明你写对了

### 9.1 三层验证

| 层        | 做法                                | 抓什么 bug               |
| --------- | ----------------------------------- | ------------------------ |
| 1. 算法层 | NumPy 版 vs 朴素 PyTorch            | 数学推导错误             |
| 2. 数值层 | Triton vs 参考实现 `assert_close` | mask、stride、dtype      |
| 3. 语义层 | 因果性/边界测试                     | "数值碰巧接近但逻辑错了" |

### 9.2 参考实现（第 1 层）

```python
def attention_ref(q, k, v, causal=False):
    scale = 1.0 / math.sqrt(q.shape[-1])
    s = (q.float() @ k.float().transpose(-2, -1)) * scale
    if causal:
        idx = torch.arange(s.shape[-1], device=q.device)
        s = s.masked_fill(idx[:, None] < idx[None, :], float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1)
    return (p @ v.float()).to(v.dtype), lse
```

要点：**fp32 计算**（`upcast`），否则参考实现自己就不准。

### 9.3 容差怎么选

| dtype | atol | rtol | 说明                                    |
| ----- | ---- | ---- | --------------------------------------- |
| fp32  | 1e-4 | 1e-4 | 只差浮点舍入                            |
| fp16  | 1e-2 | 1e-2 | 10 位尾数，attention 的输出对误差不敏感 |
| bf16  | 2e-2 | 2e-2 | 8 位尾数                                |

> 容差不是越严越好。fp16 的 attention 输出量级在 $[-1,1]$ 附近，
> 1e-2 的绝对误差已经能抓出真 bug（真 bug 通常是 1e-1 量级或整行错位）。

### 9.4 必测的边界用例

| 用例                          | 为什么                                        |
| ----------------------------- | --------------------------------------------- |
| `N = 1`                     | 循环只有一次迭代                              |
| `N = BLOCK_N`（整除）       | 走快路径，没有 mask                           |
| `N = BLOCK_N - 1` / `+ 1` | 走 mask 路径，最容易错                        |
| `causal=True`               | 三角 mask 的边界                              |
| 输入全 0                      | `qk` 全 0，`m_i=0`，检查 `l_i` 是否 = N |
| 输入放大 20 倍                | 检查数值稳定（不 nan/不溢出）                 |
| 不同 `BLOCK_M/BLOCK_N`      | 结果必须与块大小无关                          |

### 9.5 lse 是很好的诊断信号

`lse = log(sum_j exp(s_j))`。如果 `out` 看起来还行但 `lse` 差很多，说明 softmax 的
最大值/分母算错了（比如 mask 没清干净，多算了一些本不该存在的项）。

---

## 10. 性能：从能跑到跑得快

### 10.1 先算清楚理论上限

FlashAttention 的计算量（非因果）：$4 B H N^2 d$ FLOPs（两次矩阵乘各 $2N^2d$）。
访存量：$O(N^2 d^2 / M)$（M 为片上容量）。

**算术强度**（FLOPs / Bytes）很高，所以 FlashAttention 在 GPU 上是**计算密集型**，
理论上限取决于 Tensor Core / Cube 的峰值算力：

```
TFLOPS = 4 * B * H * N * N * D / 时间
```

先记住这个公式，`bench.py` 就是用它算的。

### 10.2 块大小的权衡

| 更大的 BLOCK_M                    | 更大的 BLOCK_N              |
| --------------------------------- | --------------------------- |
| 每个 program 干更多活，Q 复用更好 | 循环次数更少，K/V 加载更少  |
| 片上占用更大（Q + acc 都变大）    | 片上占用更大（K/V/qk 变大） |
| 尾块浪费可能更多                  | 尾块浪费可能更多            |

经验起点：

| HEAD_DIM | 常用 (BLOCK_M, BLOCK_N)                        |
| -------- | ---------------------------------------------- |
| 32 / 64  | (128, 64)、(64, 128)                           |
| 128      | (64, 64)、(128, 64)                            |
| 256      | (32, 64)、(64, 64) —— acc 就是 128KB，必须小 |

### 10.3 `num_warps` / `num_stages`

- `num_warps`：一个 program 用多少个 warp（GPU）。4 是默认，8 适合大 tile；
- `num_stages`：软件流水线的级数（预取下一块 K/V），2–4 常见。

昇腾上没有 warp 概念，`num_warps` 基本不用动（默认即可），`num_stages` 由后端决定。

### 10.4 用 autotune 自动搜

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64}, num_warps=4, num_stages=3),
    ],
    key=["N_CTX", "HEAD_DIM"],
)
@triton.jit
def kernel(..., BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    ...
```

第一次调用会把所有配置跑一遍（很慢），结果按 `key` 缓存。**生产环境建议离线搜好写死。**

### 10.5 测量方法（别被骗）

```python
# 1. warmup（触发编译 + 预热 cache）
for _ in range(10): fn()
# 2. 同步（NPU: torch.npu.synchronize，CUDA: torch.cuda.synchronize）
# 3. 计时
t0 = time.perf_counter()
for _ in range(50): fn()
sync()
ms = (time.perf_counter() - t0) / 50 * 1e3
```

**不 warmup 测出来的是编译时间，不同步测出来的是发射时间。**

### 10.6 还能快在哪（进阶）

| 优化                                           | 收益             | 难度 |
| ---------------------------------------------- | ---------------- | ---- |
| 因果跳过右侧块（第 8 章）                      | ~2×（因果场景） | 低   |
| 去掉 off-band 的 mask（拆两段循环）            | 5–10%           | 低   |
| `tl.exp2` 代替 `tl.exp`                    | 1–3%            | 低   |
| 用 `tl.load(..., cache_modifier=".cg")`      | 视情况           | 中   |
| persistent kernel（固定 program 数循环取任务） | 调度开销降低     | 中   |
| 融合反向传播 / 分块 softmax 的 epilogue        | 大               | 高   |
| TMA / descriptor（Hopper 及以上）              | 大               | 高   |

### 10.7 练习

1. 固定 shape，扫 `BLOCK_M ∈ {32,64,128}`、`BLOCK_N ∈ {32,64,128}`，画一张热力图；
2. 对比因果/非因果的 TFLOPS，算一下是否符合"减半"；
3. 把 `tl.exp` 换成 `tl.exp2`，看有没有提升（很小，但能建立"指令级"直觉）。

---

## 11. 昇腾 NPU 专题

> 这一章是本教材区别于其他 Triton 教程的地方。目标平台：Atlas A2/A3（910B/910C 系列）
> 乃至 Ascend 950 系列，软件栈为 **CANN + torch_npu + triton-ascend**。

### 11.1 软件栈与版本对齐

```
你的 kernel (Triton DSL)
   │  triton-ascend（提供 `triton` 包，基于 Triton 3.x 的 fork）
   ▼
Ascend NPU IR → CANN 编译器 → 昇腾二进制
   │  CANN runtime (aclnn / ascendcl)
   ▼
Ascend AI Core（Cube 做矩阵乘，Vector 做逐元素）
```

版本必须**严格配对**：

| 组件          | 说明                                                                    |
| ------------- | ----------------------------------------------------------------------- |
| CANN          | 提供 `set_env.sh`，不 source 会报 `No module named 'acl'`           |
| torch         | 与 torch_npu 同版本（torch_npu 的元数据写死了，如 `torch==2.14.0.*`） |
| torch_npu     | 提供 `torch.device("npu")`                                            |
| triton-ascend | 提供 `triton` 包；**不要**再装 PyPI 的 `triton`，会互相覆盖   |

自检：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
python -c "import torch, torch_npu, triton; print(torch.__version__, torch_npu.__version__, triton.__version__)"
python -c "import torch, torch_npu; print(torch.npu.is_available(), torch.npu.device_count())"
```

### 11.2 和 GPU 的五个差异

**1）`tl.dot` 的对齐要求更硬**

昇腾 Cube 要求 M/N/K 是 **16 的倍数**，且只吃 fp16/bf16。
所以 `BLOCK_M`、`BLOCK_N`、`HEAD_DIM` 都要 ≥16 且对齐；`HEAD_DIM` 还得是 2 的幂。

**2）grid 上限 65535（coreDim）**

报错原文：`coreDim=xxxx can't be greater than UINT16_MAX`。

- 处理：加大 `BLOCK_M` 减少 program 数，或 `export TRITON_ALL_BLOCKS_PARALLEL=1`；
- 一维 grid 最稳，二维/三维在部分版本上支持不完整。

**3）UB 只有 ~192KB**

报错原文：`ub overflow, requires xxxx bits while 1572684 bits available!`

- 处理：减小 `BLOCK_M/BLOCK_N`；`HEAD_DIM=256` 时 `acc` 一项就是 128KB，
  官方样例甚至把 acc 切片处理。

**4）没有 warp 概念**

`num_warps` 一般不用调；性能靠 tile 形状和访存连续性。

**5）`-inf` 更容易出问题**

用 `-1e6` 哨兵值（第 2.9 节）。昇腾上 nan 的传播比 GPU 更"隐蔽"。

### 11.3 一维 grid + 折叠 (B,H)

```python
grid = (num_m_blocks * B * H,)

@triton.jit
def kernel(...):
    pid = tl.program_id(0)
    pid_m = pid % NUM_M_BLOCKS
    pid_bh = pid // NUM_M_BLOCKS
```

`NUM_M_BLOCKS` 用运行时标量传进来即可（不要用 `pid` 的二维版）。

### 11.4 报错对照表

| 报错                                             | 原因                | 处理                                           |
| ------------------------------------------------ | ------------------- | ---------------------------------------------- |
| `ModuleNotFoundError: No module named 'acl'`   | 没 source CANN      | `source $ASCEND_HOME_PATH/set_env.sh`        |
| `libascendcl.so: cannot open shared object`    | `LD_LIBRARY_PATH` | 同上                                           |
| `coreDim=... can't be greater than UINT16_MAX` | program 太多        | 加大 BLOCK / 开 `TRITON_ALL_BLOCKS_PARALLEL` |
| `ub overflow, requires ...`                    | 片上装不下          | 减小 BLOCK                                     |
| `IR转换失败` / `unsupported op`              | 用了没实现的 API    | 换等价写法（本教材只用基础算子）               |
| 结果 nan                                         | 用了 `-inf`       | 换 `-1e6`                                    |
| 首次运行几十秒                                   | 编译                | 正常，设 `TRITON_CACHE_DIR`                  |

### 11.5 调试

- `TRITON_INTERPRET=1`：CPU 上用 NumPy 执行 kernel。**只适合没有动态循环上界的 kernel**
  （FlashAttention 的因果跳过会让它跑不了）；
- **NumPy 孪生实现**：本教材最推荐的方式（第 6.5 节）；
- `msProf op` / `msSanitizer`：MindStudio 的性能/内存检测工具；
- `npu-smi info`：看设备占用（多卡机器上先确认自己没抢别人的卡）。

### 11.6 多卡机器上的礼仪

- `export ASCEND_RT_VISIBLE_DEVICES=0` 指定卡；
- 先 `npu-smi info` 看哪张卡空闲（`NPU Util(%)` 低）；
- 跑 benchmark 时别开满所有核，容易影响别人。

---

## 12. 进阶路线

按难度排序，每个都能独立成一个练习：

1. **因果 off-band 免 mask**：把循环拆成"完整块（无 mask）"+"对角块（有 mask）"两段，
   和官方 `04-fused-attention.py` 的 STAGE 1/2 技巧一致；
2. **MQA / GQA**：Llama 类模型 K/V 头数少于 Q，让多个 Q 头共享一个 K/V tile，
   减少 K/V 的重复加载（推理必备）；
3. **反向传播**：用前向保存的 `O` 和 `lse` 重算 `P`，
   $dS = P \odot (dP - \mathrm{rowsum}(dP \odot P))$，$dP = dO\,V^\top$；
4. **varlen / 变长序列**：一个 batch 里序列长度不同，用 `cu_seqlens` 做偏移；
5. **滑窗注意力 / 分页 KV cache**：推理框架里的两种主流 attention 变体；
6. **split-K**：序列特别长时，把 K/V 维拆开并行，最后 reduce；
7. **和 `torch.compile` 的关系**：Inductor 后端就是把算子生成为 Triton kernel，
   看懂它生成的代码是很好的练习。

---

## 13. 附录：自测题 · 检查清单 · 术语表

### 13.1 自测题（30 题，答案要点在括号里）

**基础**

1. `tl.arange(0, 100)` 为什么不行？（只接受 2 的幂）
2. `tl.load` 的 `other` 参数作用？（mask 为 False 时的填充值）
3. `tl.max(x, 1)` 对 shape `(M, N)` 的结果 shape？（`(M,)`）
4. `tl.dot` 要求输入 dtype？（fp16/bf16；Ascend 强制）
5. `constexpr` 和普通参数的区别？（编译期 vs 运行时；影响重编译）
6. 为什么 kernel 里不能 `import numpy`？（kernel 只能包含 Triton 语言子集）
7. `tl.store` 的 dtype 要匹配吗？（要，或显式 `.to(ptr.dtype.element_ty)`）
8. `BLOCK_M=256` 时 `num_warps` 一般怎么调？（加大，如 8）

**softmax**
9. 为什么要减最大值？（防 exp 溢出）
10. 整行被 mask 时用 `-inf` 会怎样？（`-inf - -inf = nan`）
11. 分块 softmax 需要几遍扫描？（两遍：求 max/sum，再归一化）

**FlashAttention**
12. 为什么显存是 O(N)？（中间结果只存在片上）
13. 在线 softmax 的 `alpha` 是什么？（旧状态换基准的修正系数）
14. `m_new` 为什么单调不减？（取 max）
15. `l_i` 初值为什么是 0 而不是 1？（还没加任何项）
16. 因果时循环上界怎么定？（最后一个可能非零的 K 块）
17. 为什么要跳过右侧块？（整块被 mask，算了也是 0）
18. 对角块能跳过 mask 吗？（不能，块内仍有 j>i）
19. `p` 为什么要 `.to(v.dtype)`？（Cube 只吃 fp16/bf16）
20. `acc` 为什么用 fp32？（fp16 累加掉精度）
21. lse 怎么算？（`m_i + log(l_i)`）
22. 为什么除以 `l_i` 而不是 `lse`？（`l_i` 是 exp 和，lse 是它的 log）

**工程**
23. 为什么先 warmup 再计时？（避开编译）
24. TFLOPS 公式？（`4*B*H*N*N*D / t`）
25. `ub overflow` 怎么办？（减小 block）
26. `coreDim` 超限怎么办？（加大 block / 开环境变量）
27. 一维 grid 怎么拆 pid？（`%` 和 `//`）
28. 为什么要求输入 contiguous？（stride 简单、向量化好）
29. `TRITON_INTERPRET=1` 的局限？（动态循环上界不支持）
30. 怎么证明因果 mask 真的生效？（改未来 token 的 V，看前面输出是否不变）

### 13.2 写完 FlashAttention 前向的检查清单

- [ ] 一个 program = 一个 Q 块 × 一个 (b,h)
- [ ] `m_i/l_i` 是 `(BLOCK_M,)` fp32，`acc` 是 `(BLOCK_M, HEAD_DIM)` fp32
- [ ] 循环体的八行与 6.4 完全一致
- [ ] 越界行/列都 mask；`N` 不能整除时有 `EVEN_N=False` 分支
- [ ] 因果 mask 用 `-1e6`，且循环上界做了收缩
- [ ] 两个 `tl.dot` 的 shape 对得上，`p` 转成了 `v.dtype`
- [ ] 写回 dtype 与输入一致，`lse` 也存了
- [ ] 通过：`N ∈ {1, 63, 64, 65, 100, 128}` × `causal ∈ {T,F}` × `dtype ∈ {fp16, bf16}`
- [ ] 通过：因果语义测试（改未来 token，前面输出不变）
- [ ] 有性能数据：TFLOPS、和 SDPA 的对比

### 13.3 术语表

| 术语               | 含义                                                 |
| ------------------ | ---------------------------------------------------- |
| tile / block       | 一次运算处理的一小块张量（片上）                     |
| program (instance) | 一个 kernel 的并行执行单元，对应一个 tile 任务       |
| grid               | program 的总数/排布                                  |
| SRAM / UB          | 片上高速缓存（GPU 叫 shared memory/SRAM，昇腾叫 UB） |
| HBM                | 片外显存，带宽高但延迟大                             |
| Cube / Tensor Core | 矩阵乘专用单元                                       |
| 在线 softmax       | 分块计算时维护 running max/sum 的算法                |
| 算术强度           | FLOPs / Bytes，判断 compute-bound 还是 memory-bound  |
| lse                | log-sum-exp，softmax 的归一化常数（取 log）          |

### 13.4 参考资料

- Triton 官方 tutorial：`06-fused-attention.py`（最权威的对照实现）
- FlashAttention 论文：Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（2022）
- FlashAttention-2：*Faster Attention with Better Parallelism and Work Partitioning*（2023）
- triton-ascend 仓库：`docs/sources/programming-guide/migration.md`（迁移约束）、
  `ascend/examples/tutorials/04-fused-attention.py`（昇腾官方样例）
- 本仓库 `docs/fa_math.md`（推导速查）、`docs/npu_notes.md`（昇腾踩坑清单）

---

**最后一句**：FlashAttention 的 kernel 只有 60 行左右，难的不是代码，是
"为什么要这么分块、为什么 max 要在线更新、为什么 mask 要这么写"。
如果你能不看资料把第 6 章的八行推导出来，把第 7 章的循环边界说清楚，你就已经会了。
