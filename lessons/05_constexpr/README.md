# 第 05 课：constexpr 与控制流

## 本课目标

- 分清「编译期常量」和「运行时值」，知道什么时候该用哪个
- 会用 `if CONST:` 写**静态分支**：一个 kernel 源码，编译出多个特化版本
- 理解 `EVEN_M / EVEN_N / EVEN_K` 这种「对齐开关」为什么能提速（FlashAttention 就用了它）
- 知道 `range` 和 `tl.static_range` 的区别

## 1. 静态分支：一次源码，多份二进制

```python
@triton.jit
def act_kernel(x_ptr, out_ptr, n, ACT: tl.constexpr, BLOCK: tl.constexpr):
    offs = ...
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    if ACT == 0:  # ← 编译期决定
        y = x
    elif ACT == 1:
        y = tl.maximum(x, 0.0)
    else:
        y = tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=offs < n)
```

- `ACT=1` 时，生成的二进制里**根本不存在** `sigmoid` 的指令；
- 如果写成运行时参数（`act: tl.int32`），每次都要走运行时分支，三条路径都得编译进去。

**判断标准**：这个值会改变"做什么运算"（而不是"算什么数"）→ 用 constexpr。

## 2. 对齐开关：用 constexpr 省掉 mask

```python
if EVEN_K:  # K 能被 BLOCK_K 整除
    b = tl.load(b_ptr + ...)  # 不传 mask
else:
    b = tl.load(b_ptr + ..., mask=k_idx < K, other=0.0)
```

mask 不是免费的：
- 每个元素多一次比较；
- 屏蔽了向量化/合并访存的机会（编译器不敢假设连续）；
- 昇腾上还会多一次谓词处理。

FlashAttention 里 `EVEN_M` / `EVEN_N` 就是干这个的：序列长度能被 block 整除时走无 mask 的快路径。

## 3. `range` vs `tl.static_range`

```python
for i in range(0, n_blocks):  # 运行时循环：次数可变，不展开
    ...

for i in tl.static_range(0, 3):  # 编译期展开：上界必须是 constexpr
    ...
```

| | `range` | `tl.static_range` |
|---|---|---|
| 上界 | 运行时可变 | 必须 constexpr |
| 代码体积 | 一份循环体 | 展开 N 份 |
| 适用 | 数据相关循环（沿序列扫块） | 固定小循环（比如 2×2 展开、少量 unroll） |

## 4. 例题：`example.py`

三个激活函数用一个 kernel 实现，只靠 `ACT` 的 constexpr 切换。
运行后注意：`ACT=0/1/2` 是**三次不同的编译**（第一次各几十毫秒）。

## 5. 练习：`exercise.py`

把第 04 课的 matmul 改造成「带对齐开关」的版本：

1. kernel 增加 `EVEN_M / EVEN_N / EVEN_K: tl.constexpr` 三个参数；
2. 当它们为 True 时，对应的 `tl.load` / `tl.store` **不传 mask**；
3. 宿主函数根据 `M % BLOCK_M == 0` 等自动决定这三个开关；
4. 验证：对齐的形状（256×128×256）走快路径、非对齐的形状（100×37×53）走 mask 路径，结果都对；
5. 观察：对齐形状下，`EVEN_K=True` 比强制 `EVEN_K=False` 快多少（打印即可）。

这个改造就是 FlashAttention kernel 里 `EVEN_M/EVEN_N` 的来源。

## 6. 常见错误

| 错误 | 现象 |
|---|---|
| 把 constexpr 参数按运行时传（不写注解） | 静态分支失效，性能差 |
| `if` 里用运行时值判断 | 编译报错或生成低效代码 |
| `tl.static_range` 上界用了运行时值 | 编译报错 |
| 开了 `EVEN_K=True` 但形状其实不整除 | 越界读/结果错（最危险：不报错） |

## 7. 完成标准

对齐/非对齐两组结果都 PASS，并且能看到 `EVEN_K=True` 的耗时更短。
