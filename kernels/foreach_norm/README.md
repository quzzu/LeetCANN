[题单](../../README.md) · [交互图解](../../visual/index.html#045) · [四版调度](../../visual/index.html#045/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../foreach_addcdiv_scalar/README.md) · [下一题](../softmax_v2/README.md)

# 045　Foreach Norm

**√sum(a²)，每个列表元素分别求 L2 范数**

a 的形状为 [R,D]。列表打包成连续矩阵，每个成员占一行，只覆盖同形、等长的列表。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 norm。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
→ norm = [3.74166]
```

使用一行 [3,4] 和一行全零，检查输出标量个数。思考为何不能把两行合并成一次归约。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L16) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L20) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L24) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。 |
| [v4](kernel.asc#L28) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。 |

把行宽从 256 改为 257，检查是否仍按行处理。行宽改变后，还要核对每行的起始地址对齐。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 045 --extended
python leetcann.py check 045 --target npu --shape 33x257
python leetcann.py bench 045 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_norm/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_norm/examples/test_aclnn_foreach_norm.cpp) · [Host](https://gitcode.com/cann/ops-nn/tree/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_norm/op_host) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_norm/op_kernel/foreach_norm.cpp)
