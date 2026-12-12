[题单](../../README.md) · [交互图解](../../visual/index.html#049) · [四版调度](../../visual/index.html#049/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../gemma_rms_norm/README.md) · [下一题](../ada_layer_norm/README.md)

# 049　Add + LayerNorm

**h=a+b，y=(h−μ) × rstd × c + d，ε=1e-5**

a、b 的形状为 [R,D]。c、d 的形状为 [D]，供所有行共用。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y、h、rstd、mean。每行的统计量各占一个 FP32 元素。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
b = [ 0.5, -1. ,  2. ,  1. ]
c = [1.  , 0.5 , 2.  , 0.25]
d = [ 1.,  0., -1.,  0.]
→ y = [-0.09026, -0.4413 ,  0.55752,  0.29852]
→ h = [-1.5, -1. ,  3. ,  4. ]
→ rstd = [0.41534]
→ mean = [1.125]
```

输入不含可选残差偏置。c 和 d 为共享 γ、β，先核对 h，再分别核对每行均值、rstd 和 y。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L29) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L33) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L37) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。 |
| [v4](kernel.asc#L41) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。每个 block 将 2 个共享向量各加载一次，后续行直接复用。 |

把行宽从 256 改为 257，检查是否仍按行处理。行宽改变后，还要核对每行的起始地址对齐。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 049 --extended
python leetcann.py check 049 --target npu --shape 33x257
python leetcann.py bench 049 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/add_layer_norm/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/add_layer_norm/examples/test_aclnn_add_layer_norm.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/add_layer_norm/op_host/add_layer_norm_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/add_layer_norm/op_kernel/add_layer_norm.cpp)
