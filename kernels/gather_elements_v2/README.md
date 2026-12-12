[题单](../../README.md) · [交互图解](../../visual/index.html#006) · [四版调度](../../visual/index.html#006/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../mse_loss_v2/README.md) · [下一题](../rms_norm/README.md)

# 006　GatherElements V2

**y[i,j] = a[i, index[i,j]]**

数据 a 和整数索引 index 均为 [R,D]。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
index = [3, 0, 1, 1]
→ y = [ 3., -2.,  0.,  0.]
```

只处理末轴。索引取值在 [0,D) 内。主机把索引乘 4 打包为 uint32 字节偏移，先试倒序、重复和首尾交错。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L18) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L22) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L26) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。 |
| [v4](kernel.asc#L30) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。 |

把行宽从 256 改为 257，检查是否仍按行处理。行宽改变后，还要核对每行的起始地址对齐。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 006 --extended
python leetcann.py check 006 --target npu --shape 33x257
python leetcann.py bench 006 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/index/gather_elements_v2/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/index/gather_elements_v2/examples/test_aclnn_gather_elements_v2.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/index/gather_elements_v2/op_host/gather_elements_v2_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/index/gather_elements_v2/op_kernel/gather_elements_v2.cpp)
