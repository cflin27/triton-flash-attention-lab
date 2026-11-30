# Triton 入门练习册

> 目标：**先把手感练出来，再写 FlashAttention**。
> 每一课都是「讲解 → 例题 → 练习 → 自测」，总时长约 6–8 小时。
>
> ✅ 全部 8 课已在 **Ascend950DT** 上用 `triton 3.6.0` 跑通（参考答案 8/8 PASS）。

## 怎么用

```bash
# 每课三个文件
lessons/01_kernel_basics/
├── README.md      # 讲解（先读这个）
├── example.py     # 例题：完整可跑，先运行看结果，再逐行读
├── exercise.py    # 练习：有 TODO，自己填，跑通会打印 PASS
└── solution.py    # 参考答案：卡住 20 分钟以上再看
```

```bash
# 本机（macOS）——一条命令自动同步到远程 NPU 容器执行（推荐）
bash scripts/remote.sh python3 lessons/01_kernel_basics/example.py

# 或者在 NPU 机器上，用容器：
bash scripts/run_in_container.sh python3 lessons/run_all.py

# 裸机（自己装好 torch_npu + triton-ascend）：
source scripts/npu_env.sh
python lessons/01_kernel_basics/example.py
python lessons/01_kernel_basics/exercise.py     # 你的目标：全 PASS
python lessons/run_all.py                       # 一次跑完全部练习
```

本机 macOS 没有 triton，`exercise.py` 会友好提示后退出（`exit 0`），
但 **第 06 课的 NumPy 部分**可以在本机跑。

## 课程表

| # | 课程 | 学到什么 | 预计 |
|---|---|---|---|
| 01 | [kernel 基础](01_kernel_basics/) | `@triton.jit`、grid、`program_id`、`arange`、load/store、mask | 40 min |
| 02 | [形状、广播、归约](02_shapes_reduce/) | tile 语义、`[:, None]`、`tl.sum/max` 的 axis | 50 min |
| 03 | [mask 与边界](03_mask/) | `other=`、`-inf`/`-1e6` 技巧、变长行 | 50 min |
| 04 | [tl.dot 与分块矩阵乘](04_dot_matmul/) | `tl.dot`、16 对齐、K 方向累加、`acc` 形式 | 70 min |
| 05 | [constexpr 与控制流](05_constexpr/) | 编译期分支、`EVEN_*` 省 mask、`static_range` | 50 min |
| 06 | [Softmax](06_softmax/) | 数值稳定、masked softmax、**分块两遍扫描** | 70 min |
| 07 | [在线 Softmax](07_online_softmax/) | running max/alpha 修正 —— **FlashAttention 的核心** | 70 min |
| 08 | [Attention v0 → 骨架](08_attention/) | 两次 `tl.dot`、causal mask；通向 FlashAttention | 90 min |

## 学习建议

1. **每课都先跑 example.py**，把打印出来的 shape 和数值记住，建立直觉；
2. 做 exercise 时**先手写伪代码**，再翻译成 Triton；
3. 看到 `FAIL` 别急着看答案：先打印中间张量的 shape，80% 的 bug 是形状/维度搞错；
4. 每课结束在 `playground/` 里用自己的话写 3 行笔记。

## 三个反复出现的坑

| 坑 | 现象 | 原因 |
|---|---|---|
| 形状搞错 | 广播出 `(M,M)` 或报 `shape mismatch` | `[:, None]` 加错位置 |
| mask 漏了 | 结果"接近但不完全对" | 最后一块越界元素参与了归约 |
| `-inf` 参与运算 | 出现 `nan` | `-inf - -inf`；改用 `-1e6` |
