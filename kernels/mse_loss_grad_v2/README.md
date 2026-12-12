[题单](../../README.md) · [交互图解](../../visual/index.html#029) · [四版调度](../../visual/index.html#029/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../silu_grad/README.md) · [下一题](../logit/README.md)

# 029　MSE Grad V2

**2 × (a−b) × c，reduction=none**

a、b、c 的形状为 [R,D]。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
b = [ 0.5, -1. ,  2. ,  1. ]
c = [1.  , 0.5 , 2.  , 0.25]
→ y = [-5.,  1., -4.,  1.]
```

a 为预测，b 为目标，c 为上游梯度。交换 a 和 b 后，检查与 005 的对称性有什么不同。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L19) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L23) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L27) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。允许把多行合为最多 1024 个元素的 tile。 |
| [v4](kernel.asc#L31) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。 |

在 33×257 的输入上，v2 处理 33 行，v3 将 8481 个元素合并为 9 个 tile。最后一个 tile 含 289 个元素。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 029 --extended
python leetcann.py check 029 --target npu --shape 33x257
python leetcann.py bench 029 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/mse_loss_grad_v2/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/mse_loss_grad_v2/examples/test_aclnn_mse_loss_grad_v2.cpp) · [Host](https://gitcode.com/cann/ops-nn/tree/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/mse_loss_grad_v2/op_host) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/mse_loss_grad_v2/op_kernel/mse_loss_grad_v2.cpp)
