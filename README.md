# 手写 FlashAttention：Triton → 昇腾 NPU

> An interactive lab for learning Triton by hand-writing FlashAttention —
> a 1100-line tutorial, 8 hands-on lessons, and a kernel verified on Ascend 950 NPU.

> 📘 **教材在 [TUTORIAL.md](TUTORIAL.md)** —— 从 Triton 心智模型讲到能自己手写出 FlashAttention 前向 kernel。
> 🧪 **练习册在 [lessons/](lessons/)** —— 8 课，每课「讲解 + 例题 + 带 TODO 的练习 + 自测」，Mac 上也能跑第 07 课的 NumPy 版。
> `src/` 下的代码是**参考答案**，不是给你抄的：请先在 `lessons/` 和 [`playground/`](playground/) 里自己写。

用 OpenAI Triton 从零实现 FlashAttention 前向算子，目标是在**昇腾 NPU（Ascend 910B / 950）** 上跑通。
本机（macOS）负责写代码 + 数值验证，远程服务器负责真正上板。

---

## 目录结构

```
.
├── src/flash_attn_lab/
│   ├── reference.py     # 朴素 PyTorch 参考实现（oracle，O(N²) 显存）
│   ├── numpy_fa.py      # NumPy 分块 + 在线 softmax —— kernel 的可执行伪代码
│   ├── triton_fa.py     # ★ Triton FlashAttention kernel（本项目主角）
│   ├── device.py        # CPU / CUDA / NPU 设备探测
│   └── testing.py       # 数值容差
├── tests/
│   ├── test_reference.py    # 参考实现自检（vs SDPA / logsumexp / 因果性）
│   ├── test_numpy_fa.py     # 分块算法验证（含非整除 N、数值稳定性）
│   └── test_triton_fa.py    # kernel 正确性（本机自动 skip，NPU 上跑）
├── scripts/
│   ├── npu_env.sh       # source 它：CANN 环境变量 + venv + 版本打印
│   ├── setup_npu.sh     # 远程一键装环境（torch/torch_npu/triton-ascend）
│   ├── check_env.py     # 环境自检 + kernel 冒烟 + 精度对照
│   ├── smoke_add.py     # 最小 Triton 向量加（先确认工具链没坏）
│   └── bench.py         # 性能对比：triton vs SDPA vs 朴素实现
├── TUTORIAL.md          # ★ 教材：从 Triton 入门到手写 FlashAttention
├── lessons/             # ★ 练习册：8 课「讲解 + 例题 + 练习 + 自测」
│   ├── 01_kernel_basics/    # kernel/grid/mask
│   ├── 02_shapes_reduce/    # 广播/归约
│   ├── 03_mask/             # mask 与边界
│   ├── 04_dot_matmul/       # tl.dot 与分块矩阵乘
│   ├── 05_constexpr/        # 编译期分支/对齐开关
│   ├── 06_softmax/          # 数值稳定 + 分块
│   ├── 07_online_softmax/   # 在线 softmax（本机可跑 NumPy 版）
│   ├── 08_attention/        # 毕业设计：手写 FlashAttention
│   └── run_all.py           # 一次跑完全部练习
├── playground/          # 你自己的草稿目录
├── docs/
│   ├── fa_math.md       # 在线 softmax / 分块 / 因果 mask 推导（速查）
│   └── npu_notes.md     # 昇腾约束、版本矩阵、报错对照表
└── Makefile
```

---

## 1. 本机（macOS）能做什么、不能做什么

**不能**直接跑 Triton：官方只发布 Linux 轮子。

```console
$ uv pip install triton
hint: Wheels are available for `triton` (v3.9.0) on the following platforms:
      `manylinux_2_27_aarch64`, `manylinux_2_27_x86_64`, `manylinux_2_28_aarch64`, ...
```

所以本机的定位是 **写代码 + 验算法**，`make test` 会跑：

- 参考实现 vs PyTorch SDPA（因果/非因果、fp16/bf16）
- NumPy 分块版 vs 参考实现：分块边界、`N` 不能整除、大 logits 不溢出
- Triton 测试自动 skip（不假装测过）

```console
$ make test
40 passed, 1 skipped
```

> **kernel 为什么不在本机执行？** 除了装不了 triton，还有个坑：即使拷 Linux 轮子进容器，
> `TRITON_INTERPRET=1` 也跑不了这个 kernel —— interpreter 把所有标量参数（含 constexpr）
> 都变成 1 元素张量，`range()` 只认字面量上界，而这里因果分支的循环上界依赖 `pid_m`，
> 是设备端算出来的。所以本机用 `numpy_fa.py`（同一套循环的 NumPy 版）保证算法正确，
> kernel 本身的执行留给远程。

---

## 2. 远程 NPU

**推荐：容器里跑**（机器上已有 Ascend 镜像，自带对齐好的 torch/torch_npu/triton）：

```bash
# 最省事：在本地 Mac 上直接跑（自动打包 → 上传 → 容器内执行）
bash scripts/remote.sh python3 lessons/01_kernel_basics/example.py

# 或者在远程机器上起容器
bash scripts/run_in_container.sh                              # 起容器 fa-learn
bash scripts/run_in_container.sh python3 lessons/run_all.py --sol
bash scripts/run_in_container.sh python3 -m pytest tests/ -q
```

原理就是抄机器上 `/root/docker.sh` 的启动方式：`--privileged` + `--device=/dev/davinciN`
+ 挂 `/usr/local/Ascend/driver`、`/usr/local/Ascend/firmware`、`/etc/ascend_install.info`。
（少了 `--privileged`，容器里 `torch.npu.is_available()` 会是 False。）

**或者：裸机三步**（需要自己对齐 torch_npu 版本）

```bash
# 0) 把仓库弄到服务器：git clone / rsync -avz . user@host:~/flash-attn-lab

# 1) 装环境（会检查 npu-smi / CANN / python，然后建 venv 装依赖）
bash scripts/setup_npu.sh

# 2) 每个新 shell 先 source（CANN 的 set_env.sh + venv + PYTHONPATH）
source scripts/npu_env.sh

# 3) 冒烟 → 正确性 → 性能
python scripts/smoke_add.py
pytest tests/test_triton_fa.py -v
python scripts/bench.py --sizes 512,1024,2048,4096 --dtype bf16 --causal
```

版本必须严格配对（`torch_npu` 的元数据里写死了 `torch==2.14.0.*`）：

| 组件 | 默认值 | 覆盖方式 |
|---|---|---|
| torch / torch_npu | 2.14.0 / 2.14.0 | `TORCH_VER=... TORCH_NPU_VER=...` |
| triton-ascend | 3.2.0 | `TRITON_ASCEND_VER=...` |
| python | python3.11 | `PYTHON_BIN=...` |
| 镜像源 | 官方 PyPI | `PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple` |

**不要同时装 PyPI 的 `triton` 和 `triton-ascend`** —— 两者都提供 `triton` 包，会互相覆盖。

详细约束（`tl.dot` 的 16 对齐、UB 溢出、coreDim 65535、报错对照表）见 [`docs/npu_notes.md`](docs/npu_notes.md)。

---

## 3. kernel 导读

完整代码在 [`src/flash_attn_lab/triton_fa.py`](src/flash_attn_lab/triton_fa.py)，核心只有 8 行：

```python
qk    = tl.dot(q, tl.trans(k)) * sm_scale        # S_ij = Q_i K_j^T * scale
qk    = tl.where(offs_m[:, None] >= n_offs[None, :], qk, NEG_INF)   # 因果 mask
m_ij  = tl.maximum(m_i, tl.max(qk, 1))            # 合并行最大值
qk    = qk - m_ij[:, None]                       # 减最大值防溢出
p     = tl.math.exp(qk)                          # 未归一化权重
alpha = tl.math.exp(m_i - m_ij)                  # 旧状态的修正系数
l_i   = l_i * alpha + tl.sum(p, 1)               # 更新分母
acc   = acc * alpha[:, None]                     # 旧的输出累加器跟着缩放
acc   = tl.dot(p.to(v.dtype), v, acc)            # 累加 P_ij @ V_j
```

对应关系：一个 program = 一个 Q 块 × 一个 (batch, head)；内层循环沿序列方向扫 K/V 块。
推导见 [`docs/fa_math.md`](docs/fa_math.md)。

为 NPU 做的四个工程决定（都写在代码注释里）：

1. **`(B,H)` 折叠成 BH** —— kernel 只处理 `(BH, N, D)` 3D 张量，stride 显式传入；
2. **一维 grid** —— 昇腾按 core 分发 program，一维最稳；`pid % num_m` / `pid // num_m` 自己拆；
3. **`-1e6` 代替 `-inf`** —— `exp(-1e6 - m)` 下溢成 0，且不会出现 `-inf - -inf = nan`；
4. **`EVEN_M` / `EVEN_N` 两个 constexpr** —— `N` 整除时省掉 mask 走快路径，否则用 mask 兜底。

---

## 4. 当前状态

| 项 | 状态 |
|---|---|
| 本机测试（参考实现 + NumPy 分块版，40 项） | ✅ 全通过（macOS CPU） |
| Triton kernel 在真实 NPU 上 | ✅ **12/12 通过**（Ascend950DT，fp16/bf16 × 因果/非因果 × 非整除 N） |
| 8 课练习的参考答案 | ✅ **8/8 全通过**（同一台 NPU） |
| 性能（bf16，单卡，BLOCK 128×64） | 非因果 N=2048：**66 TFLOPS / 0.129 ms**；因果 N=2048：45 TFLOPS / 0.095 ms；比朴素实现快 5–6× |

实测环境（容器内）：`torch 2.10.0` + `torch_npu 2.10.0.post7` + `triton 3.6.0`（triton-ascend）
+ CANN 9.2.1，宿主 Ascend950DT ×8，每卡 56 个 AI Core。宿主机**不要**直接 pip 装 torch_npu，
版本很难对齐；用容器跑：见下方「远程 NPU」。

---

## 5. 练习路线（由易到难）

1. **调参**：`bench.py` 扫 `BLOCK_M/BLOCK_N`，看 NPU 上哪个组合最快；再试 `triton.autotune`。
2. **省掉 off-band 的 mask**：因果时对角线左侧的块不需要 `tl.where`，拆成两段循环
   （官方 `04-fused-attention.py` 的 STAGE 1/2 技巧），能再快一点。
3. **MQA / GQA**：K/V 的 head 数少于 Q 时，让多个 Q head 共享 K/V tile（Llama 推理必需）。
4. **反向传播**：用前向保存的 `O` 和 `lse` 重算 `P`，见 `docs/fa_math.md` §5。
5. **varlen / 滑窗 / 分页 KV cache**：工程化的最后一步。

---

## 6. FAQ

**Q: 为什么用 `-1e6` 而不是 `-inf`？**
A: 整行被 mask 时 `m_i` 会变成 `-inf`，再算 `exp(m_i - m_ij)` 就是 `-inf - -inf = nan`。
`-1e6` 在 `exp` 里同样等价于 0，但全程是有限数。

**Q: `N` 不是 16 的倍数怎么办？**
A: 本项目用 `EVEN_N=False` 走 mask 路径，能算；但官方样例要求整除并直接 skip 这类 shape。
昇腾上非对齐访存会慢，所以生产代码一般会把序列 pad 到 128。

**Q: `ub overflow` 怎么办？**
A: 减小 `BLOCK_M/BLOCK_N`，或降低 `HEAD_DIM`。UB 只有 ~192KB，`acc` 是 fp32 很吃空间。

**Q: 为什么 `HEAD_DIM` 必须 2 的幂？**
A: `tl.arange(0, HEAD_DIM)` 的要求；昇腾 Cube 另外要求它是 16 的倍数。

**Q: 和 `torch.nn.functional.scaled_dot_product_attention` 比谁快？**
A: 单看前向，官方 SDPA / `npu_fusion_attention` 通常更快（高度调优的融合算子）。
手写 kernel 的价值是：可定制（GQA、滑窗、varlen、融合），以及理解它为什么快。
