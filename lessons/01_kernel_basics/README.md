# 第 01 课：kernel 基础 —— 向量加

## 本课目标

- 知道一个 Triton kernel 长什么样、怎么启动
- 理解 `grid` / `program_id` / `BLOCK` 三者的关系
- 会用 `tl.arange` / `tl.load` / `tl.store` / `mask`
- 能独立写出「任意长度」的逐元素算子

## 1. 一个 kernel 的解剖

```python
@triton.jit
def axpy_kernel(x_ptr, y_ptr, out_ptr, a, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)  # ① 我是第几个 program
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # ② 我负责哪些下标
    mask = offs < n_elements  # ③ 哪些下标是有效的
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)  # ④ 读
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, a * x + y, mask=mask)  # ⑤ 算 + 写
```

| 行 | 在做什么 | 类比 CUDA |
|---|---|---|
| ① | 拿到本 program 的编号 | `blockIdx.x` |
| ② | 算出这个 program 负责的 1024 个下标 | `tid + blockIdx*BLOCK` |
| ③ | 越界保护（最后一块通常不满） | `if (i < n)` |
| ④ | **一次读 1024 个元素**（不是循环！） | 每个线程读 1 个，共 1024 线程 |
| ⑤ | 一次写 1024 个元素 | 同上 |

**最重要的认知转变**：② 里的 `offs` 是一个**长度为 BLOCK 的张量**，不是标量。
`tl.load` 返回的 `x` 也是长度为 BLOCK 的张量，`a * x + y` 是这 1024 个元素同时运算。

## 2. 启动：grid 怎么算

```python
n = 10007
BLOCK = 1024
grid = (triton.cdiv(n, BLOCK),)  # = (10,)
axpy_kernel[grid](x, y, out, a, n, BLOCK=BLOCK)
```

- `triton.cdiv(n, BLOCK)` = `ceil(n / BLOCK)`，这里 = 10；
- 会启动 **10 个 program**，编号 0..9；
- 前 9 个各处理 1024 个元素，第 10 个只处理 `10007 - 9*1024 = 791` 个 → 所以需要 mask。

**自测**：`n = 1024` 时 grid 是几？`n = 1025` 时是几？（答案：1 和 2）

## 3. `BLOCK: tl.constexpr` 是什么意思

加了这个注解，`BLOCK` 就是**编译期常量**。编译器知道它是 1024，才能：
- 决定用几个线程/几条向量指令；
- 计算片上内存需求；
- 展开循环。

所以 `BLOCK` 换一个值 = 重新编译一次。数据相关的量（`n_elements`、`a`）**不要**加 constexpr。

## 4. `tl.arange` 的限制

```python
tl.arange(0, 1024)  # OK
tl.arange(0, 1000)  # 报错！必须是 2 的幂
tl.arange(0, 10007)  # 更不行
```

所以循环/分块的粒度永远是 2 的幂，非 2 的幂的数据长度靠 mask 兜底。

## 5. 例题：`example.py`

运行它：

```bash
python lessons/01_kernel_basics/example.py
```

它做了四件事：
1. 用 `axpy` 算 `a*x + y`，和 PyTorch 对比；
2. 打印 grid 数量，验证你对 `cdiv` 的理解；
3. 用 `n=10007`（非 2 的幂）验证 mask；
4. 测一下耗时（含 warmup 和不含的区别）。

## 6. 练习：`exercise.py`

三个函数，都是逐元素算子，难度递增：

| 函数 | 要做什么 | 提示 |
|---|---|---|
| `fill_tensor(x, value)` | 把张量填成常数 | 只需要 `tl.store`，不需要 load |
| `scale_inplace(x, a)` | 原地 `x *= a` | 读和写同一个指针，注意 `mask` |
| `add_vectors(x, y)` | `x + y`，任意长度 | 和例题几乎一样，但**没有 `out` 参数**，要自己 `torch.empty_like` |

要求：三个函数对任意 `n`（包括 `n=1`、`n=10007`）都正确，`BLOCK` 自选（建议 1024）。

## 7. 常见错误

| 错误 | 现象 | 原因 |
|---|---|---|
| `tl.arange(0, n)` | 编译报错 | n 不是 2 的幂 |
| 忘记 mask | 段错误 / 结果最后几个数是垃圾 | 越界读写 |
| `grid=(n // BLOCK,)` | 最后一块没算 | 整除丢余数，要用 `cdiv` |
| 把 `n` 写成 constexpr | 换个长度就重编译，慢 | 数据相关量不要 constexpr |

## 8. 完成标准

```bash
$ python lessons/01_kernel_basics/exercise.py
  [PASS] fill: ...
  [PASS] scale: ...
  [PASS] add (n=10007): ...
  结果：3/3 通过
```
