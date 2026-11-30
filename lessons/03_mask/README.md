# 第 03 课：mask 与边界

## 本课目标

- 分清 mask 的两种用途：**防越界** 和 **逻辑屏蔽**
- 会用 `other=`，知道 `-inf` 什么时候会把结果变成 `nan`
- 能处理「变长行」（每行有效长度不同）这种真实场景

## 1. mask 的两种用途

**用途一：防越界（必需）**

```python
cols = tl.arange(0, BLOCK_N)
mask = cols < N  # 最后一块通常不满
x = tl.load(ptr + cols, mask=mask, other=0.0)
```

`other=0.0` 让被 mask 的位置**不访问内存**，返回 0。不写 `other` 会得到未定义值（可能是垃圾）。

> 为什么不是「跳过」？因为 Triton 是 SIMD 语义：一个 tile 里的元素同时被处理，
> 只能"读 0 代替"，不能"少读几个"。所以 mask 之后的运算要保证 0 不影响结果。

**用途二：逻辑屏蔽（注意力必需）**

```python
qk = tl.where(rows[:, None] >= cols[None, :], qk, -1.0e6)  # 因果
```

被屏蔽的位置不是"不参与"，而是"参与但权重为 0"。在 softmax 里，权重为 0 等价于
`exp(-inf) = 0`。

## 2. `-inf` 的陷阱

用 `-inf` 做逻辑屏蔽很自然：

```python
qk = tl.where(mask, qk, float("-inf"))
m = tl.max(qk, 1)  # 如果整行都被屏蔽 → -inf
p = tl.exp(qk - m[:, None])  # -inf - (-inf) = nan  ← 整行 nan
```

**只要一行里所有元素都被屏蔽，就会 nan。** 三个解决方向：

| 方案 | 写法 | 说明 |
|---|---|---|
| 大负数 | `-1.0e6` | `exp(-1e6 - m) = 0`，等价且安全（推荐） |
| 夹住最大值 | `m = tl.maximum(m, -1e30)` | 保留 `-inf` 的语义，但要小心后续 |
| 保证每行非空 | 因果注意力天然成立（对角线） | 只在特定场景可用 |

本课程统一用 `-1.0e6`。

## 3. 用 0 做 `other` 时的归约陷阱

**求和**：`other=0.0` 正好，因为 0 不改变和。

**求最大值**：`other=0.0` 会出错！如果真实数据全是负数，最大值会变成那个 0。
必须 `other=float("-inf")`。

```python
x = tl.load(ptr + cols, mask=mask, other=float("-inf"))  # 求 max 时
```

**求平均**：不能用 `other=0.0` 直接除 `BLOCK_N`，要除以**有效元素个数**。

## 4. 变长行（varlen）：真实场景

一个 batch 里每条序列长度不同（推理时的 padding、变长文本）：
`x` 是 `(M, N)` 的 padded 张量，`lens` 是 `(M,)` 的真实长度。

```python
length = tl.load(lens_ptr + row)
mask = cols < length
```

## 5. 例题：`example.py`

按行求和，但只加前 `lens[row]` 个元素。观察：
- `other=0.0` 对求和是安全的；
- 换成 `tl.max` 就必须把 `other` 改成 `-inf`。

## 6. 练习：`exercise.py`

| 任务 | 说明 |
|---|---|
| `masked_softmax(x, lens)` | 每行只对前 `lens[i]` 个元素做 softmax，其余位置输出 0 |
| `causal_row_sum(x)` | 只对下三角（`j <= i`）求和，得到一个 `(M,)` 向量 |

第二个是因果注意力的雏形：`rows[:, None] >= cols[None, :]` 就是这个 mask。

要求：用 `-1.0e6` 而不是 `-inf`；被屏蔽位置输出 0。

## 7. 常见错误

| 错误 | 现象 |
|---|---|
| 求 max 时 `other=0.0` | 全负数输入时结果是 0 |
| 用 `-inf` 且整行被屏蔽 | nan |
| softmax 后没把屏蔽位置清零 | 输出里有非零的"幽灵概率" |
| `mask` 的 shape 少了 `[None, :]` | 广播成错误形状 |

## 8. 完成标准

两组用例全 PASS，并且 `masked_softmax` 在 `lens` 含 0/1/最大值时都不 nan。
