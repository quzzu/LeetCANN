[题单](../../README.md) · [交互图解](../../visual/index.html#002) · [四版调度](../../visual/index.html#002/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../squared_relu/README.md) · [下一题](../swi_glu/README.md)

# 002　GLU

**a × σ(b)**

输入是一个连续 FP32 张量 [R,2D]。每行前 D 个元素记作 a，后 D 个记作 b。输出为 [R,D]。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
b = [ 0.5, -1. ,  2. ,  1. ]
→ y = [-1.24492,  0.     ,  0.8808 ,  2.19318]
```

给前半行置零，检查后半行再大也不能打开一个值为零的输入。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L17) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L21) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L25) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。 |
| [v4](kernel.asc#L29) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。 |

试算第 r 行两个分量的起点。它们相差 D，后一行的起点则要前进 2D。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 002 --extended
python leetcann.py check 002 --target npu --shape 33x257
python leetcann.py bench 002 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/glu/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/glu/examples/test_aclnn_glu.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/glu/op_host/glu_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/glu/op_kernel/glu.cpp)
