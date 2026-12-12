[题单](../../README.md) · [交互图解](../../visual/index.html#012) · [四版调度](../../visual/index.html#012/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/cube_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../mat_mul_v3/README.md) · [下一题](../relu/README.md)

# 012　BatchMatMul V3

**C[b] = A[b] @ B[b]**

A 为 [B,M,K]，B 矩阵为 [B,K,N]，连续 FP16 输入，FP32 累加和输出。M、K 为 32 的倍数，N 为 64 的倍数，K ≤ 256。无偏置和转置。每个批次各有一对矩阵。

## 手算一组输入

令 A 的左上 2×2 区域为 [[1,2],[3,4]]，B 的对应区域为 [[2,0],[1,3]]，其余元素填零。用 32×32 与 32×64 的矩阵运行，C 的左上角应为 [[4,6],[10,12]]。第二批改为单位矩阵 A，输出应等于第二批的 B。

批次之间没有广播。为两个批次使用不同的 A、B，故意把第一批置零以检查跨批串写。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L6) | 单个 Cube 核处理 16×16 的输出块，K 每次前进 16。 |
| [v2](kernel.asc#L10) | 按输出块编号轮转分核，每块独占累加器，跨 K 块累加。 |
| [v3](kernel.asc#L14) | 扩大到 32×32 输出块与 32 的 K 步长，减少搬运和指令次数。 |
| [v4](kernel.asc#L18) | 按 32×64 条带调度，完整 A 面板只加载一次，供两个相邻的 32×32 输出块使用。 |

手算一次 M=64、K=96、N=128 时每批的输出块数和乘加调用数。v4 每批分配 4 个条带，每条带写回 2 个块。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 012 --extended
python leetcann.py check 012 --target npu --shape 3x64x96x128
python leetcann.py bench 012 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/matmul/batch_mat_mul_v3/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/matmul/batch_mat_mul_v3/examples/test_aclnn_batchmatmul.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/matmul/batch_mat_mul_v3/op_host/op_tiling/batch_mat_mul_v3_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/matmul/batch_mat_mul_v3/op_kernel/batch_mat_mul_v3.cpp)
