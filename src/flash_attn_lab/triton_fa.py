"""Triton FlashAttention 前向算子 —— 本项目的主角。

整体结构与 `numpy_fa.py` 一一对应：

    program_id  ->  一个 Q 块 (BLOCK_M 行) × 一个 (batch, head)
    for 每个 K/V 块 (BLOCK_N 列)：
        qk = q @ k^T * scale
        mask（因果 / 越界）
        m_new = max(m_i, rowmax(qk))
        p = exp(qk - m_new)
        alpha = exp(m_i - m_new)
        l_i = l_i*alpha + rowsum(p)
        acc = acc*alpha + p @ v
    out = acc / l_i

几个工程决定（都是为了在 Ascend NPU 上也能跑，理由都写在注释里）：

1. **B*H 折叠成一个维度**：kernel 只看到 (BH, N, D) 的 3D 张量，stride 显式传入；
2. **一维 grid**：grid = NUM_M_BLOCKS * BH，kernel 内部 `pid % num_m` 拆开。
   昇腾的 coreDim 上限是 65535，一维 grid 最稳（官方样例也是 1D）。
3. **序列长度保持运行时参数**：一个编译产物能吃所有 N，扫不同长度不用重新编译
   （官方样例则是把 N_CTX 做成 constexpr，代价是换长度要重编）。
4. **用 -1e6 代替 -inf 做 mask**：`exp(-1e6 - m)` 直接下溢成 0，既正确又不会
   产生 inf/nan（否则 `-inf - -inf = nan` 会污染整行）。
5. **BLOCK 尺寸 / HEAD_DIM 都是 16 的倍数**：昇腾 Cube 单元对 `tl.dot` 有对齐要求；
   HEAD_DIM 还必须是 2 的幂（`tl.arange` 的要求）。
6. **EVEN_M / EVEN_N 两个 constexpr**：N 能整除时省掉 mask，走快路径。

注意：Triton 的 CPU interpreter（`TRITON_INTERPRET=1`）**跑不了这个 kernel**。
它把所有标量参数（包括 constexpr）都变成 1 元素张量，`range()` 只认字面量上界，
而这里的循环上界是设备端算出来的。算法正确性请用 `numpy_fa.py`（同一套循环的
NumPy 版）在本地验证，kernel 的真实验证放到 NPU/GPU 上。
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # noqa: BLE001 - macOS 上没有 triton
    HAS_TRITON = False
    triton = None
    tl = None


# 说明：mask 用「很大的负数」而不是 -inf —— exp(-1e6 - m) 下溢成 0，
# 且不会出现 -inf - -inf = nan。这里直接内联字面量，因为 Triton 不允许
# kernel 访问普通的模块级全局变量（3.6 起会直接编译报错）。


if HAS_TRITON:
    # fmt: off
    @triton.jit
    def _fa_fwd_kernel(
        Q, K, V, Out, Lse, sm_scale,
        stride_qbh, stride_qm, stride_qd,
        stride_kbh, stride_kn, stride_kd,
        stride_vbh, stride_vn, stride_vd,
        stride_obh, stride_om, stride_od,
        N_CTX, NUM_M_BLOCKS,
        HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    ):
    # fmt: on
        # ---- 1. 定位：我这个 program 负责哪个 Q 块、哪个 (b,h) ----
        pid = tl.program_id(0)
        pid_m = pid % NUM_M_BLOCKS
        pid_bh = pid // NUM_M_BLOCKS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # (BLOCK_M,)
        offs_n = tl.arange(0, BLOCK_N)  # (BLOCK_N,)
        offs_d = tl.arange(0, HEAD_DIM)  # (HEAD_DIM,) 必须是 2 的幂

        # ---- 2. 加载 Q（整个前向都驻留在片上，对应论文里的 Q tile）----
        q_ptrs = Q + pid_bh * stride_qbh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        if EVEN_M:
            q = tl.load(q_ptrs)
        else:
            q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

        # ---- 3. 在线 softmax 的三个状态（fp32 累加）----
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # 行最大值
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)  # 行 exp 和
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)  # 行输出

        # 因果时，对角线以右的块整块被 mask 掉，直接不扫（省一半访存/计算）。
        # 上界依赖本 Q 块的行号，只能是设备端算出来的运行时值；
        # Triton 支持 scf.for 动态上界，Ascend 后端也支持（官方样例同样这么写）。
        total_blocks = tl.cdiv(N_CTX, BLOCK_N)
        if CAUSAL:
            n_blocks = tl.minimum(tl.cdiv((pid_m + 1) * BLOCK_M, BLOCK_N), total_blocks)
        else:
            n_blocks = total_blocks

        k_base = K + pid_bh * stride_kbh
        v_base = V + pid_bh * stride_vbh

        # ---- 4. 沿着 K/V 序列方向流式扫块 ----
        for bn in range(0, n_blocks):
            start_n = bn * BLOCK_N
            n_offs = start_n + offs_n  # (BLOCK_N,) 本块覆盖的列下标

            k_ptrs = k_base + n_offs[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = v_base + n_offs[:, None] * stride_vn + offs_d[None, :] * stride_vd
            if EVEN_N:
                k = tl.load(k_ptrs)
                v = tl.load(v_ptrs)
            else:
                col_ok = n_offs[:, None] < N_CTX
                k = tl.load(k_ptrs, mask=col_ok, other=0.0)
                v = tl.load(v_ptrs, mask=col_ok, other=0.0)

            # S_ij = Q_i K_j^T * scale      (BLOCK_M, BLOCK_N) fp32
            qk = tl.dot(q, tl.trans(k)) * sm_scale

            # 因果 mask：第 i 行只能看 j <= i
            if CAUSAL:
                qk = tl.where(offs_m[:, None] >= n_offs[None, :], qk, -1.0e6)
            # 尾块越界列（N 不能整除 BLOCK_N 时）
            if not EVEN_N:
                qk = tl.where(n_offs[None, :] < N_CTX, qk, -1.0e6)

            # ---- 在线 softmax 更新（核心，只有这 6 行）----
            m_ij = tl.maximum(m_i, tl.max(qk, 1))  # 新的行最大值
            qk = qk - m_ij[:, None]  # 减最大值，防溢出
            p = tl.exp(qk)  # 未归一化权重（exp2 更快，这里用 exp 便于对照）
            alpha = tl.exp(m_i - m_ij)  # 旧状态要乘的修正系数
            l_i = l_i * alpha + tl.sum(p, 1)  # 更新分母
            acc = acc * alpha[:, None]  # 旧的输出累加器跟着缩放

            # P @ V 累加到 acc：p 要转成 fp16/bf16，Cube 才吃得下
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

        # ---- 5. 归一化 + 写回 ----
        # lse = ln(sum_j exp(s_j)) = m_i + ln(l_i)
        lse = m_i + tl.log(l_i)
        out_ptrs = Out + pid_bh * stride_obh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        acc = acc / l_i[:, None]

        if EVEN_M:
            tl.store(out_ptrs, acc.to(Out.dtype.element_ty))
            tl.store(Lse + pid_bh * N_CTX + offs_m, lse)
        else:
            row_ok = offs_m < N_CTX
            tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=row_ok[:, None])
            tl.store(Lse + pid_bh * N_CTX + offs_m, lse, mask=row_ok)


def _check_inputs(q, k, v, block_m, block_n, head_dim):
    if not HAS_TRITON:
        raise RuntimeError(
            "没有可用的 triton。macOS 上装不了（官方只有 Linux 轮子），"
            "请到 NPU 服务器上跑：见 README「远程 NPU 三步」。"
        )
    assert q.shape == k.shape == v.shape, (q.shape, k.shape, v.shape)
    assert q.dim() == 4, "期望 (B, H, N, D)"
    is_pow2 = head_dim & (head_dim - 1) == 0
    assert head_dim % 16 == 0 and is_pow2, f"HEAD_DIM={head_dim} 需为 16 的倍数且是 2 的幂"
    for name, b in (("BLOCK_M", block_m), ("BLOCK_N", block_n)):
        assert b % 16 == 0, f"{name}={b} 需为 16 的倍数（昇腾 Cube 对齐要求）"
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"不支持的 dtype: {q.dtype}")


def flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    sm_scale: float | None = None,
    block_m: int = 128,
    block_n: int = 64,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashAttention 前向。

    Args:
        q, k, v: (B, H, N, D)，同一 dtype，非连续会内部 contiguify。
            NPU 上请用 fp16/bf16（Cube 单元只吃这两种）；fp32 仅用于 CPU/GPU 调试对照。
        causal: 因果 mask
        sm_scale: 默认 1/sqrt(D)
        block_m / block_n: 分块大小；NPU 上常见 128/64、64/128、32/64
        num_warps / num_stages: 不传则用后端默认（Ascend 上一般不用调）

    Returns:
        out: (B, H, N, D)，dtype 与 v 一致
        lse: (B, H, N) fp32
    """
    b, h, n, d = q.shape
    _check_inputs(q, k, v, block_m, block_n, d)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)

    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    bh = b * h
    # 把 (B, H) 折叠成 BH：kernel 只处理 3D，省掉一次除法/取模
    qf, kf, vf = qc.view(bh, n, d), kc.view(bh, n, d), vc.view(bh, n, d)

    out = torch.empty_like(qf)
    lse = torch.empty((bh, n), dtype=torch.float32, device=q.device)

    num_m = triton.cdiv(n, block_m)
    grid = (num_m * bh,)

    kwargs: dict = dict(
        HEAD_DIM=d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CAUSAL=causal,
        EVEN_M=(n % block_m == 0),
        EVEN_N=(n % block_n == 0),
    )
    if num_warps is not None:
        kwargs["num_warps"] = num_warps
    if num_stages is not None:
        kwargs["num_stages"] = num_stages

    _fa_fwd_kernel[grid](
        qf,
        kf,
        vf,
        out,
        lse,
        float(sm_scale),
        qf.stride(0),
        qf.stride(1),
        qf.stride(2),
        kf.stride(0),
        kf.stride(1),
        kf.stride(2),
        vf.stride(0),
        vf.stride(1),
        vf.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        n,
        num_m,
        **kwargs,
    )
    return out.view(b, h, n, d), lse.view(b, h, n)


# 兼容两种叫法
flash_attn = flash_attn_forward
