[题单](../../README.md) · [交互图解](../../visual/index.html#032) · [四版调度](../../visual/index.html#032/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../logit_grad/README.md) · [下一题](../foreach_abs/README.md)

# 032　Modulate

**a × (1+b) + c**

a 的形状为 [R,D]。b、c 的形状为 [D]，供所有行共用。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
b = [ 0.5, -1. ,  2. ,  1. ]
c = [1.  , 0.5 , 2.  , 0.25]
→ y = [-2.  ,  0.5 ,  5.  ,  6.25]
```

取单批，b、c 为共享 scale 和 shift。令 b=−1 并检查全部行是否等于 c。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L19) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L23) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L27) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。 |
| [v4](kernel.asc#L31) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。每个 block 将 2 个共享向量各加载一次，后续行直接复用。 |

把行宽从 256 改为 257，检查是否仍按行处理。行宽改变后，还要核对每行的起始地址对齐。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 032 --extended
python leetcann.py check 032 --target npu --shape 33x257
python leetcann.py bench 032 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/vfusion/modulate/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/vfusion/modulate/examples/test_aclnn_modulate.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/vfusion/modulate/op_host/modulate_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/vfusion/modulate/op_kernel/modulate.cpp)
