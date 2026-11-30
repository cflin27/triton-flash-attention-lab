# 第 06 课：Softmax

## 本课目标

- 写出数值稳定的 softmax
- 处理「一行装不进一个 block」的情况：**分块 + 多遍扫描**
- 为第 07 课的在线 softmax 铺路

## 1. 公式与数值稳定

$$
\mathrm{softmax}(x)_j=\frac{e^{x_j}}{\sum_k e^{x_k}}
=\frac{e^{x_j-m}}{\sum_k e^{x_k-m}},\quad m=\max_k x_k
$$

为什么要减 $m$：`exp(100)` 已经溢出成 inf，`exp(-100)` 下溢成 0。减去最大值后，最大的指数项是 $e^0=1$。

## 2. 一个 block 装得下时

```python
@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)
```

注意 `other=-inf`：求 max 时越界位置不能是 0（否则全负数行最大值会变成 0）；
而 `exp(-inf - m) = 0` 又不影响求和。

## 3. 一行装不下时：分块 + 三遍扫描

如果一行有 8192 个元素，而 `BLOCK=1024`：

```
第 1 遍：扫所有块，求全局最大值 m
第 2 遍：扫所有块，求 sum(exp(x - m))
第 3 遍：扫所有块，写 exp(x - m) / s
```

```python
m = -inf
for start in range(0, N, BLOCK):
    x = load(chunk)
    m = tl.maximum(m, tl.max(x, 0))

s = 0.0
for start in range(0, N, BLOCK):
    x = load(chunk)
    s += tl.sum(tl.exp(x - m), 0)

for start in range(0, N, BLOCK):
    x = load(chunk)
    store(exp(x - m) / s)
```

代价：**数据被读了 3 遍**。第 07 课的在线 softmax 能把它压到 2 遍。

## 4. 例题：`example.py`

单块 softmax，包括：
- 正常行；
- 含全 `-inf` 行的矩阵（提示：这样会 nan，看看怎么坏的）；
- 和 `torch.softmax` 对比。

## 5. 练习：`exercise.py`

实现 `softmax_chunked(x, block)`：**要求 `BLOCK < N`**，用三遍扫描完成。
验证 `N ∈ {1024, 1000, 8192}`、`BLOCK ∈ {256, 1024}` 全对。

额外要求：处理 `-inf` 输入时不要 nan（提示：`m` 是 `-inf` 时，整行输出 0 更安全）。

## 6. 常见错误

| 错误 | 现象 |
|---|---|
| 忘了减最大值 | 大 logits 时 inf/nan |
| 求 max 时 `other=0.0` | 全负数行结果错 |
| 分块时每块各自 softmax | 每块的和是 1，但整行不是 |
| 第三遍又算了 max | 多一次全量扫描，慢 |

## 7. 完成标准

所有形状/块大小组合 PASS；`N=8192` 时不会 nan。
