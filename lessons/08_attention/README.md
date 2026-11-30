# 第 08 课：Attention v0 → FlashAttention 骨架

## 本课目标

- 用两个 `tl.dot` 写出 attention
- 加因果 mask
- 把第 07 课的在线 softmax 塞进循环里 → **手写 FlashAttention**

## 1. 数学回顾

$$
O=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt d}\right)V
$$

两个矩阵乘：`qk = Q @ K^T`（第一个 dot），`acc = P @ V`（第二个 dot）。
中间的 softmax 是逐元素 + 行归约，不占 dot。

## 2. v0：把整行序列当成一个 block（仅用于理解）

一个 program 处理 `BLOCK_M` 行，列方向一次读到 `N`（要求 `N ≤ BLOCK_N`）：

```python
q = load(Q)  # (BM, D)
k = load(K)  # (BN, D)
qk = tl.dot(q, tl.trans(k)) * sm_scale  # (BM, BN)
qk = tl.where(cols < N, qk, -1e6)
p = tl.exp(qk - tl.max(qk, 1)[:, None])
p = tl.where(cols < N, p, 0.0)
acc = tl.dot(p.to(v.dtype), v)  # (BM, D)
out = acc / tl.sum(p, 1)[:, None]
```

问题：`BLOCK_N` 必须 ≥ N，序列一长就爆片上内存。所以必须分块。

## 3. 分块 + 在线 softmax = FlashAttention

```
program = 一个 Q 块 × 一个 (b,h)
  ├─ 加载 Q 块，常驻片上
  ├─ m_i, l_i, acc 初始化
  ├─ for 每个 K/V 块：
  │     qk = Q @ K^T * scale
  │     mask（因果 / 越界）
  │     m_new = max(m_i, max(qk))
  │     p = exp(qk - m_new)
  │     alpha = exp(m_i - m_new)
  │     l_i = l_i * alpha + sum(p)
  │     acc = acc * alpha + p @ V
  │     m_i = m_new
  └─ out = acc / l_i，写回
```

和 v0 的唯一区别：**softmax 的归一化被拆到循环里做**，每次只处理一块 K/V。

## 4. 例题：`example.py`

v0 的完整实现（非因果 + 因果各一个开关），验证它和参考实现一致。
跑通它，确认你理解了两个 dot 的 shape。

## 5. 毕业设计：`exercise.py`

把 v0 改造成分块版本。骨架已经给你：pid 拆分、stride、偏移都写好了，
只需要补四处：

| TODO | 内容 | 提示 |
|---|---|---|
| 1 | 加载 Q 块 | `offs_m[:, None] < N_CTX` 做 mask |
| 2 | 初始化 m_i / l_i / acc | `tl.full` / `tl.zeros`，注意 dtype fp32 |
| 3 | 循环上界 | 因果时收缩到对角块（`cdiv((pid_m+1)*BLOCK_M, BLOCK_N)`） |
| 4 | 循环体 | 8 行在线更新 + 两个 dot |
| 5 | 收尾 | `acc / l_i`，写回，注意 dtype |

验证用例（`atol=1e-2`）：

- `(1,2,128,64)` 非因果
- `(2,2,256,64)` 因果
- `(1,1,100,64)` 因果 + N 不能整除（走 mask 路径）
- `(2,2,512,128)` 非因果 + head_dim=128

## 6. 写完后的自检清单

- [ ] 一个 program 只处理一个 Q 块和一个 (b,h)
- [ ] `m_i/l_i` 是 `(BLOCK_M,)`，`acc` 是 `(BLOCK_M, HEAD_DIM)`
- [ ] 循环里 `qk` 是 `(BLOCK_M, BLOCK_N)`
- [ ] `p` 进 dot 前 `.to(v.dtype)`
- [ ] 因果 mask 用 `-1e6`
- [ ] 越界行/列都 mask
- [ ] 最后除的是 `l_i`，写回 dtype 正确

## 7. 卡住了怎么办

1. 先只做**非因果**，跑通再加因果；
2. 把 `BLOCK_M` 设小（比如 16）打印中间结果（可以借助 `torch` 对拍，把 kernel 的输出和
   「手工分块算的」对比）；
3. 还是不行，看 `solution.py` 或 `src/flash_attn_lab/triton_fa.py`（两者基本一致），
   对照你缺的是哪一段。

## 8. 完成标准

四组用例全 PASS。恭喜，你已经手写出了 FlashAttention 前向。
