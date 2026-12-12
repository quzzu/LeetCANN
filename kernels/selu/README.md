[题单](../../README.md) · [交互图解](../../visual/index.html#021) · [四版调度](../../visual/index.html#021/schedule) · [本题代码](kernel.asc) · [调度实现](../../include/vector_tiles.h) · [参考计算](../../lab/reference.py) · [上一题](../celu/README.md) · [下一题](../softplus/README.md)

# 021　SELU

**λ × [max(a,0)+α × (exp(min(a,0))−1)]**

a 的形状为 [R,D]。D 的范围是 1 到 1024。数据计算采用 FP32。输出顺序为 y。

## 手算一组输入

```text
a = [-2.,  0.,  1.,  3.]
→ y = [-1.52017,  0.     ,  1.0507 ,  3.1521 ]
```

λ≈1.050701，α≈1.673263。比较 019、020 的负半轴极限，检查缩放是否作用于两侧。

## 四种实现

| 入口 | 本版的变化 |
|---|---|
| [v1](kernel.asc#L16) | 单核按行读取，使用 DataCopyPad 处理任意有效行宽。 |
| [v2](kernel.asc#L20) | 按行号对 block 数取余，轮转分配给多个向量核。 |
| [v3](kernel.asc#L24) | 连续分段，起点和长度均满足 32 字节对齐时使用 DataCopy。允许把多行合为最多 1024 个元素的 tile。 |
| [v4](kernel.asc#L28) | 两份输入和输出缓冲。预取下一块，在下一轮写回上一块，最后排空队列。 |

在 33×257 的输入上，v2 处理 33 行，v3 将 8481 个元素合并为 9 个 tile。最后一个 tile 含 289 个元素。

## 运行

从项目根目录执行。第一条在 CPU 上用 C++ 功能模型核对，后两条需要 Atlas A3 和配套软件。

```bash
python leetcann.py check 021 --extended
python leetcann.py check 021 --target npu --shape 33x257
python leetcann.py bench 021 --target npu --blocks 8
```

[测试口径与限制](../../docs/guide.md) · [本机结果](../../docs/verification.md)

## ops-nn 阅读入口

[算子规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/selu/README.md) · [调用样例](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/selu/examples/test_aclnn_selu.cpp) · 此快照按 A3 产品支持表选题，仅参考公式和接口。
