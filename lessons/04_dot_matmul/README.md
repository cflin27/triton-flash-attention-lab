# 第 04 课：`tl.dot` 与分块矩阵乘

## 本课目标

- 会用 `tl.dot`，知道它对形状/dtype 的硬性要求
- 理解「K 方向分块累加」——FlashAttention 的两个 dot 都是这个套路
- 能写出一个能处理任意形状的 matmul kernel

## 1. `tl.dot` 的三条铁律

```python
acc = tl.dot(a, b)  # (M,K) @ (K,N) -> (M,N)，fp32
acc = tl.dot(a, b, acc)  # 累加形式：acc += a @ b
```

| 铁律 | 说明 |
|---|---|
| 形状 | `(M,K) @ (K,N)`，M/N/K 都要 ≥ 16 |
| 对齐 | **昇腾要求 16 的倍数**；NVIDIA 建议 16 的倍数 |
| dtype | 输入 fp16/bf16（昇腾只能这两种），累加器 fp32 |

`tl.dot` 对应硬件矩阵乘单元（Tensor Core / Cube），是整个算子算力的来源。
**它不做的**：加 bias、激活、softmax——那些是逐元素运算，自己写。

## 2. 分块矩阵乘：为什么 K 要循环

一个 program 只算输出 `(BLOCK_M, BLOCK_N)` 的一小块，但这一块要累加 `K` 个数：

```
C[i,j] = sum_k A[i,k] * B[k,j]
         └──────── K 方向切成 BLOCK_K 一段一段累加 ────────┘
```

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
for k0 in range(0, K, BLOCK_K):
    a = tl.load(A + rows[:, None] * K + (k0 + kk)[None, :], ...)  # (BM, BK)
    b = tl.load(B + (k0 + kk)[:, None] * N + cols[None, :], ...)  # (BK, BN)
    acc = tl.dot(a, b, acc)  # 关键：累加，不是覆盖
```

**这就是 FlashAttention 循环体的雏形**：外层是"我这个 program 负责哪块输出"，
内层沿某个维度流式加载、`tl.dot` 累加。

## 3. 输出写回

```python
tl.store(C + rows[:, None] * N + cols[None, :], acc.to(C.dtype.element_ty), mask=...)
```

`acc` 是 fp32，输出通常是 fp16，所以要 `.to(...)`。

## 4. 例题：`example.py`

一个完整的、带边界 mask 的 matmul：`grid = (cdiv(M, BM), cdiv(N, BN))`，K 方向循环累加。
注意看三处 mask：
- A 的 mask：行越界 + K 越界
- B 的 mask：K 越界 + 列越界
- C 的 store mask：行/列越界

## 5. 练习：`exercise.py`

| 任务 | 说明 |
|---|---|
| `matmul(a, b)` | 把 kernel 主体补完（load → dot 累加 → store） |
| `matmul_bias(a, b, bias)` | 在 epilogue 加 bias：`C = A@B + bias` |

要求：支持任意 `M/N/K`（包括不是 16 倍数的，比如 100×37×53）。
数据用 fp16，对比 fp32 参考结果时容差给 `1e-2`。

## 6. 常见错误

| 错误 | 现象 |
|---|---|
| `acc = tl.dot(a, b)` 放在循环里 | 只保留最后一次的结果 |
| K 方向 mask 忘了 | 越界读到垃圾，结果偏大 |
| 输出没 `.to()` | dtype 不匹配报错 |
| `BLOCK_K` 不是 16 的倍数 | 昇腾编译失败或结果错 |
| 行列 stride 写反 | 结果完全错（但形状对，最难查） |

## 7. 完成标准

4 组形状（含非对齐）全 PASS，且改 `BLOCK_M/BLOCK_N/BLOCK_K` 结果不变。
