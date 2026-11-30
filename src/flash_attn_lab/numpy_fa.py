"""NumPy 版 FlashAttention：Triton kernel 的「可执行伪代码」。

为什么要写这个？
    本机是 macOS，装不了 Triton（官方只发 Linux 轮子），所以在本地没法跑 kernel。
    但 FlashAttention 真正的难点是**算法**：分块 + 在线 softmax（running max/sum）
    + 因果 mask 的边界，这些跟硬件无关。

    这里用 NumPy 把 kernel 的双层循环、逐块更新 m_i / l_i / acc 原样写一遍，
    本机纯 CPU 就能验证逻辑（含不能整除的 N、mask 边界），
    然后把它逐行翻译成 Triton 就是 kernel 了。

与 Triton kernel 的对应关系：
    for 每个 Q 块 (BLOCK_M 行)          -> tl.program_id(0)
        m_i, l_i, acc 初始化            -> tl.full / tl.zeros
        for 每个 K/V 块 (BLOCK_N 列)    -> 内层 for 循环
            qk = q @ k^T * scale        -> tl.dot(q, tl.trans(k))
            qk = mask(qk)               -> tl.where(...)
            m_new = max(m_i, rowmax(qk))-> tl.maximum(m_i, tl.max(qk, 1))
            p = exp2(qk - m_new)        -> tl.math.exp2(...)
            alpha = exp2(m_i - m_new)   -> 缩放旧 acc / l_i
            acc = acc*alpha + p @ v     -> tl.dot(p, v, acc)
        out = acc / l_i                 -> tl.store
"""

from __future__ import annotations

import math

import numpy as np

# log2(e)：用 exp2 代替 exp。GPU/NPU 上 exp2 是一条硬件指令，比 exp 快，
# 而且 softmax 里的 max 也一起搬到 log2 域，数值上完全等价（只差浮点舍入）。
LOG2E = 1.4426950408889634


def flash_attention_blockwise_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    sm_scale: float | None = None,
    block_m: int = 64,
    block_n: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """分块在线 softmax 版本的注意力（fp32 计算）。

    Returns:
        out: (B,H,N,D) float32
        lse: (B,H,N)  float32，自然对数域的 log-sum-exp
    """
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    assert q.shape == k.shape == v.shape
    b, h, n, d = q.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)

    # kernel 里把 scale 折进 log2 域的常数：qk_log2 = qk * sm_scale * log2e
    scale_log2 = sm_scale * LOG2E

    out = np.empty((b, h, n, d), dtype=np.float32)
    lse = np.empty((b, h, n), dtype=np.float32)

    for i0 in range(0, n, block_m):
        i1 = min(i0 + block_m, n)
        bm = i1 - i0
        q_blk = q[:, :, i0:i1, :]  # (B,H,BM,D)

        # 在线 softmax 的三个状态
        m_i = np.full((b, h, bm), -np.inf, dtype=np.float32)  # 行最大值（log2 域）
        l_i = np.zeros((b, h, bm), dtype=np.float32)  # 行 exp 和
        acc = np.zeros((b, h, bm, d), dtype=np.float32)  # 行输出累加器

        # 因果：只看 j <= i，所以 K/V 块最多扫到第 i1-1 列
        hi = i1 if causal else n

        for j0 in range(0, hi, block_n):
            j1 = min(j0 + block_n, n)
            k_blk = k[:, :, j0:j1, :]  # (B,H,BN,D)
            v_blk = v[:, :, j0:j1, :]

            # qk 直接算成 log2 域：log2(e) * scale * q·k
            qk = np.matmul(q_blk, np.swapaxes(k_blk, -1, -2)) * scale_log2  # (B,H,BM,BN)

            if causal:
                rows = np.arange(i0, i1)[:, None]
                cols = np.arange(j0, j1)[None, :]
                qk = np.where(rows >= cols, qk, -np.inf)

            m_new = np.maximum(m_i, qk.max(axis=-1))  # 上限合并
            alpha = np.exp2(m_i - m_new)  # 旧状态的修正系数
            p = np.exp2(qk - m_new[..., None])  # 本块的（未归一化）权重
            l_i = l_i * alpha + p.sum(axis=-1)
            acc = acc * alpha[..., None] + np.matmul(p, v_blk)
            m_i = m_new

        out[:, :, i0:i1, :] = acc / l_i[..., None]
        # lse = ln(sum_j exp(s_j)) = m_i * ln2 + ln(l_i)
        lse[:, :, i0:i1] = m_i * math.log(2.0) + np.log(l_i)

    return out, lse
