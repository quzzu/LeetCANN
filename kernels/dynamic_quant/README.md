[题单](../../README.md) · [交互图解](../../visual/index.html#010) · [四版调度](../../visual/index.html#010/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../layer_norm_v4/README.md) · [下一题](../mat_mul_v3/README.md)

# 010　DynamicQuant

**q=roundEven(a/scale)，scale=max(abs(a))/127**

a 的形状为 [R,D]。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 q、scale。每行的统计量各占一个 FP32 元素。q 为 INT8，scale 为 FP32。

## 手算一组输入

```text
a = [-127. ,    1.5,    2.5,  127. ]
→ q = [-127,    2,    2,  127]
→ scale = [1.]
```

逐行对称 INT8，不使用平滑参数。全零行约定 scale=1。检查符号、整数码和每行 scale，反量化误差应在半步长附近或更小。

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
python leetcann.py check 010 --extended
python leetcann.py check 010 --target npu --shape 33x257
python leetcann.py bench 010 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/quant/dynamic_quant/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/quant/dynamic_quant/examples/test_aclnn_dynamic_quant.cpp) · [Host 切分](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/quant/dynamic_quant/op_host/dynamic_quant_tiling.cpp) · [Kernel 入口](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/quant/dynamic_quant/op_kernel/dynamic_quant.cpp)
