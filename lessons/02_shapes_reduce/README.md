# 第 02 课：形状、广播、归约

## 本课目标

- 建立「每一行代码都要问：现在是几维」的习惯
- 掌握 `[:, None]` / `[None, :]` 的广播
- 会用 `tl.max` / `tl.sum` 的 axis，并把结果广播回去

## 1. 形状是第一公民

Triton 里每个变量都是**块（tile）**，有明确的 shape。写代码时在注释里标出来：

```python
rows = tl.arange(0, BLOCK_M)  # (BLOCK_M,)
cols = tl.arange(0, BLOCK_N)  # (BLOCK_N,)

a = rows[:, None]  # (BLOCK_M, 1)
b = cols[None, :]  # (1, BLOCK_N)
c = a + b  # (BLOCK_M, BLOCK_N)  广播
d = a * 10  # (BLOCK_M, 1) 每个元素乘 10
```

这和 PyTorch 完全一样。**唯一的新东西是**：这里的 shape 是编译期确定的（由 constexpr 决定）。

## 2. 归约：把一维"压掉"

```python
x = tl.load(...)  # (M, N)
row_max = tl.max(x, 1)  # (M,)     沿第 1 维（列）压掉
row_sum = tl.sum(x, 1)  # (M,)
col_max = tl.max(x, 0)  # (N,)     沿第 0 维（行）压掉
```

记忆法：`axis=1` 就是"对每一行做归约，得到一个数"。

归约结果少一维，要参与后续运算时用 `[:, None]` 补回来：

```python
x = x - row_max[:, None]  # (M,N) - (M,1) → (M,N)
```

**忘了 `[:, None]`** 会怎样？`(M,N) - (M,)` 广播成 `(M,N)`（按最后一维对齐，M 必须等于 N），
要么报错，要么算出完全错误的结果——这是新手第一个大坑。

## 3. 二维索引：用两个一维拼出坐标矩阵

```python
offs_m = tl.arange(0, BLOCK_M)  # (M,)
offs_n = tl.arange(0, BLOCK_N)  # (N,)
ptr = X + offs_m[:, None] * N + offs_n[None, :]  # (M,N) 的指针矩阵
```

这就是"一次 load 一个 2D tile"的写法。注意 `* N` 是行 stride（连续张量里一行有 N 个元素）。

## 4. 例题：按行去均值

给一个 `(M, N)` 矩阵，每行减去该行均值：

```python
@triton.jit
def center_kernel(x_ptr, out_ptr, M, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)  # 一个 program 处理一行
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / N  # 标量
    tl.store(out_ptr + row * N + cols, x - mean, mask=mask)
```

这里 `N` 做成了 constexpr（因为要参与 `BLOCK_N` 相关的编译期决定），
真实场景更常见的是把 `N` 做成运行时值、`BLOCK_N` 固定，再用 mask 处理尾巴。

## 5. 练习：`exercise.py`

两个任务：

| 任务 | 输入输出 | 关键点 |
|---|---|---|
| `add_bias(x, bias)` | `(M,N) + (N,)` → `(M,N)` | 把 `bias` 读成 `(N,)`，用 `[None, :]` 广播 |
| `affine(x, gamma, beta)` | `y = x*gamma + beta`，`gamma/beta` 是 `(N,)` | 两次广播，注意 dtype |

`BLOCK_M` / `BLOCK_N` 用 constexpr，按 2D tile 的写法加载（`offs_m[:, None]`）。

## 6. 常见错误

| 错误 | 结果 |
|---|---|
| `x - mean` 而不加 `[:, None]` | 广播错位，数值全错 |
| `tl.load` 的 mask 只写了 `offs_m` 没写 `offs_n` | 越界 |
| 行 stride 写成 `1` | 读到同一行 |
| 用 `tl.sum(x, 0)` 想求行和 | 实际求的是列和 |

## 7. 完成标准

`python lessons/02_shapes_reduce/exercise.py` 三组用例全 PASS。
