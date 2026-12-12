[题单](../../README.md) · [交互图解](../../visual/index.html#004) · [四版调度](../../visual/index.html#004/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../swi_glu/README.md) · [下一题](../mse_loss_v2/README.md)

# 004　GELU × Mul

**GELU_tanh(a) × b**

输入是一个连续 FP32 张量 [R,2D]。每行前 D 个元素记作 a，后 D 个记作 b。输出为 [R,D]。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
b = [ 0.5, -1. ,  2. ,  1. ]
→ y = [-0.0227 , -0.     ,  1.68238,  2.99636]
```

固定 b=1，先和 026 对拍。上游有不同近似模式，本题使用 tanh 近似，试算 a=±1 的结果。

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
python leetcann.py check 004 --extended
python leetcann.py check 004 --target npu --shape 33x257
python leetcann.py bench 004 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/gelu_mul/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/gelu_mul/examples/test_aclnn_gelu_mul.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/gelu_mul/op_host/gelu_mul_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/gelu_mul/op_kernel/gelu_mul.cpp)
