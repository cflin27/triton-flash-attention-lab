# 第 07 课：在线 Softmax（FlashAttention 的核心）

## 本课目标

- 理解「分块 + 不知道全局最大值」时的困境
- 掌握 running max / `alpha` 修正 —— **FlashAttention 循环体就是这 8 行**
- 把 softmax 的读取次数从 3 遍降到 2 遍

## 1. 困境

第 06 课的三遍扫描有个前提：**先扫一遍拿到全局 max**。
但在 FlashAttention 里，K/V 是一块一块流式读进来的，每读一块就想"顺便"把结果算掉，
不想为了 max 再倒回去读一遍（K/V 可能非常大，甚至来自 KV cache）。

问题：看到一个分数 `s` 时，`m` 还没定下来，`exp(s - m)` 没法算。

## 2. 解法：先按当前 m 算，发现更大的 m 就回头修正

维护 `(m, l)`：

$$
m_{\text{new}}=\max(m,\ \max_{\text{chunk}} s),\qquad
\alpha=e^{m-m_{\text{new}}},\qquad
l_{\text{new}}=\alpha\cdot l+\sum_{\text{chunk}} e^{s-m_{\text{new}}}
$$

- `alpha` 是「旧状态换基准」的修正系数，因为 $m$ 单调不减，所以 $\alpha\le1$；
- 每个 chunk 只读一次，**总读取次数 = 2**（计算用一遍，写回用一遍）。

### 数字例子

数据 `[1, 2, 3, 4]`，chunk=2：

| 步骤 | chunk | m | l | 说明 |
|---|---|---|---|---|
| 初始 | — | -inf | 0 | |
| 1 | [1,2] | 2 | $e^{-1}+e^{0}=1.368$ | 第一次直接算 |
| 2 | [3,4] | 4 | $1.368\cdot e^{-2} + (e^{-1}+e^{0}) = 0.185+1.368=1.553$ | 旧状态乘 $\alpha=e^{2-4}$ |

验证：$\sum e^{s-4}=e^{-3}+e^{-2}+e^{-1}+e^0=0.0498+0.135+0.368+1=1.553$ ✓

## 3. 代码

```python
m = -inf
l = 0.0
for each chunk:
    x = load(chunk)
    m_new = tl.maximum(m, tl.max(x, 0))
    l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
    m = m_new
# 第二遍：写回
for each chunk:
    store(exp(x - m) / l)
```

**注意**：softmax 只需要 `(m, l)`；到了 FlashAttention 还要多维护一个
输出累加器 `acc`，它也要跟着乘 `alpha`。这就是第 08 课的事。

## 4. 例题：`example.py`（本机就能跑！）

这个是 **NumPy 版**，不依赖 triton，所以 macOS 上也能运行：

```bash
python lessons/07_online_softmax/example.py
```

它会打印每一步 `(m, l)` 的演化，并和 `scipy/torch` 的 softmax 对比。

## 5. 练习：`exercise.py`

把在线 softmax 写成 Triton kernel（一行一个 program，沿行方向分块）：

```python
m = -inf
l = 0.0
for start in range(0, N, BLOCK):
    ...
```

要求：`BLOCK < N`，两遍扫描，和 `torch.softmax` 对比 `atol=1e-5`。

## 6. 常见错误

| 错误 | 现象 |
|---|---|
| 忘记 `l * alpha` | 前面 chunk 的贡献全丢，结果偏小 |
| 用新的 m 去修正旧的 l，但没乘 alpha | 同上 |
| `m` 初值用 0 | 数据全负数时偏大 |
| 第二遍又算一次 max | 白多一遍扫描（正确但慢） |

## 7. 完成标准

`N ∈ {1024, 1000, 8192}`、`BLOCK ∈ {256, 1024}` 全 PASS。
写完后你应该能闭着眼说出：**为什么 alpha 必须存在**。
