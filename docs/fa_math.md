# FlashAttention 数学推导（一页纸版本）

## 1. 标准注意力

给定 $Q,K,V \in \mathbb{R}^{N\times d}$（单个 head）：

$$
S = \frac{QK^\top}{\sqrt d} \in \mathbb{R}^{N\times N},\qquad
P = \mathrm{softmax}(S)\ (\text{按行}),\qquad
O = PV \in \mathbb{R}^{N\times d}.
$$

朴素实现的问题：$S$ 和 $P$ 都是 $N\times N$，$N=8192$ 时单头就是 256 MB（fp16 也要 128 MB），
显存直接爆掉，而且这矩阵写完就要扔掉（推理时），完全是浪费。

注意力真正的访存/计算量级：

| 方法 | 显存 | HBM 读写 | 计算 |
|---|---|---|---|
| 朴素 | $O(N^2)$ | $O(N^2 d)$ | $O(N^2 d)$ |
| FlashAttention | $O(N)$ | $O(N^2 d^2 / M)$ 块内复用 | $O(N^2 d)$ |

计算量没变，变的是**把中间结果留在片上（SRAM/UB），只把最终结果写回显存**。

## 2. 在线 softmax（online softmax）

softmax 需要整行的最大值和指数和，而 FlashAttention 是分块扫 K/V 的，
扫到第 $j$ 块时还不知道后面会不会出现更大的 $s$。解决方法：**维护状态，发现更大的最大值时回头修正**。

对一行，记已扫过的块上的状态：

$$
m^{(j)} = \max_{t\le j} s_t,\qquad
\ell^{(j)} = \sum_{t\le j} e^{s_t - m^{(j)}},\qquad
a^{(j)} = \sum_{t\le j} e^{s_t - m^{(j)}} v_t .
$$

来了新块（下标集合 $\mathcal{B}$）后，先算块内最大值：

$$
m_{\text{new}} = \max\left(m^{(j)},\ \max_{t\in\mathcal{B}} s_t\right),
$$

修正系数 $\alpha = e^{m^{(j)} - m_{\text{new}}} \le 1$，然后

$$
\ell_{\text{new}} = \alpha\,\ell^{(j)} + \sum_{t\in\mathcal{B}} e^{s_t - m_{\text{new}}},\qquad
a_{\text{new}} = \alpha\,a^{(j)} + \sum_{t\in\mathcal{B}} e^{s_t - m_{\text{new}}} v_t .
$$

最后 $O = a/\ell$。

**为什么可以这样**：softmax 对整行缩放不敏感，$\alpha$ 只是把旧状态从「以 $m^{(j)}$ 为基准」
换算到「以 $m_{\text{new}}$ 为基准」，是一个纯粹的重新标定。由于 $m$ 单调不减，$\alpha \le 1$，
不会溢出；而减去 $m_{\text{new}}$ 保证指数项 $\le 1$，也不会溢出。

代码里就是这 6 行（`triton_fa.py` / `numpy_fa.py` 完全一致）：

```python
m_ij  = maximum(m_i, rowmax(qk))
qk    = qk - m_ij
p     = exp(qk)
alpha = exp(m_i - m_ij)
l_i   = l_i * alpha + rowsum(p)
acc   = acc * alpha + p @ v
m_i   = m_ij
```

## 3. 分块与 tiling

一个 program 负责 $B_M$ 行 Q（$Q_i$），常驻片上；然后沿序列方向以 $B_N$ 为步长扫 K/V：

- 每次的中间结果 $S_{ij}\in\mathbb{R}^{B_M\times B_N}$、$P_{ij}$ 都只在片上活着，
  下一块来了就覆盖 —— 这就是 $O(N)$ 显存的来源；
- 循环体是两次矩阵乘 $Q_iK_j^\top$ 和 $P_{ij}V_j$，正好喂给 GPU 的 Tensor Core /
  NPU 的 Cube 单元，计算单元几乎不空转。

片上容量（NPU 的 UB 约 192 KB/AICore，GPU 的 SRAM 约 100–228 KB/SM）决定了块大小：
`BLOCK_M × HEAD_DIM`（Q）+ `BLOCK_N × HEAD_DIM`（K/V）+ `BLOCK_M × HEAD_DIM`（acc，fp32）
必须塞得下，否则就是昇腾上最常见的 `ub overflow` 报错。

## 4. 因果 mask

因果注意力要求第 $i$ 行只看 $j \le i$，即 $S$ 只用下三角。分块之后：

- 对角块**左侧**的块：整块都满足 $j \le i$，不需要 mask；
- 对角块**右侧**的块：整块都被 mask 掉，**根本不用算**。

所以因果时循环上界从 $N$ 收缩到第 $i$ 行所在块，计算量近似减半：

$$
\text{FLOPs}_{\text{causal}} \approx \tfrac12\,\text{FLOPs}_{\text{full}} .
$$

代码里就是 `n_blocks = cdiv((pid_m + 1) * BLOCK_M, BLOCK_N)`。

实现上还要注意：**不能真的写 `-inf`**。如果某一行整行都被 mask，`m_i` 会是 `-inf`，
再算 `exp(m_i - m_ij)` 就得到 `nan`。所以用 `-1e6` 这种「足够负的常数」：
`exp(-1e6 - m) = 0`，行为正确，且全程没有 inf/nan。

## 5. 反向传播（还没实现，留作练习）

FlashAttention 的反向利用前向保存的 $O$ 和 $L=\mathrm{lse}$ 重算 $P$：

$$
dS = P \odot \left(dP - \mathrm{rowsum}(dP \odot P)\right),\qquad
dP = dO\,V^\top,
$$

其中第二项是 softmax 的 Jacobian 化简结果。然后用 $dV = P^\top dO$、$dQ = dS\,K$、$dK = dS^\top Q$
把梯度也分块累加。复杂度仍是 $O(N^2 d)$，但显存只要 $O(N)$。
