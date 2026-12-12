[← 题单](../README.md) · [验证方法](guide.md)

# 本机功能验证记录

**52 题 · 208 个版本 · 25,844 次 CPU 功能检查通过**，另有 21 个单元测试通过。每次检查对应一个题号、版本、输入和逻辑 block 上限。不同上限在较短的输入上可能得到同样的实际分块数。

环境为 Windows x86-64、Python 3.14、NumPy 2.4.4 和 Zig 0.14.1 提供的 Clang。编译时启用 LC_HOST_TEST，运行 [C++ 功能模型](../tests/host/ascend_model.h)。逐元素核对每份输出，并检查输入完整性与输出两端哨兵。

**设备端状态**　没有使用毕昇编译器、CANN 仿真器或 Atlas A3 硬件验证。下表没有硬件耗时或加速比。C++ 模型中的队列、拷贝、向量指令和 Cube 分形均以同步方式模拟，未覆盖设备上的调度、异步读写冲突、真实缓冲容量和指令精度限制。

## 可复现命令

在项目根目录执行。每条命令均可加 --json 文件名保存按题结果。前三条各 8544 次，后三条合计 212 次。

```bash
python leetcann.py check all --extended
python leetcann.py check all --extended --seed 42 --blocks 11
python leetcann.py check all --extended --seed 0 --blocks 5
python leetcann.py check 1-10,13-52 --shape 1024x1024
python leetcann.py check 11,12 --shape 1x256x128x256
python leetcann.py check 12 --shape 3x256x128x256
python -m unittest discover -s tests -v
```

向量输入每轮包括宽度 1、7、8、9、31、32、63、65、127、256、257、511、1023、1024。矩阵输入覆盖 K=32、64、96、256，另有 K=128 的大矩阵。随机种子、输入生成和特殊值见 [reference.py](../lab/reference.py)。

## 逐题结果

最大绝对误差取本次各组中所有浮点输出的最大值，包括辅助输出。通过条件同时考虑相对和绝对容差，详见[测试口径](guide.md)。整数码单独要求完全一致。不同 CPU、编译器和 NumPy 版本的最后几位可能不同。

| 题号 | 题目 | 对拍次数 | 最大绝对误差 |
|---|---|---:|---:|
| 001 | [SquaredReLU](../kernels/squared_relu/README.md) | 508 | 4.768e-07 |
| 002 | [GLU](../kernels/glu/README.md) | 508 | 6.014e-07 |
| 003 | [SwiGLU](../kernels/swi_glu/README.md) | 508 | 1.842e-06 |
| 004 | [GELU × Mul](../kernels/gelu_mul/README.md) | 508 | 1.513e-06 |
| 005 | [MSE Loss V2](../kernels/mse_loss_v2/README.md) | 508 | 1.103e-05 |
| 006 | [GatherElements V2](../kernels/gather_elements_v2/README.md) | 508 | 0 |
| 007 | [RMSNorm](../kernels/rms_norm/README.md) | 508 | 6.104e-05 |
| 008 | [Add + RMSNorm](../kernels/add_rms_norm/README.md) | 508 | 6.104e-05 |
| 009 | [LayerNorm V4](../kernels/layer_norm_v4/README.md) | 508 | 1.719e-05 |
| 010 | [DynamicQuant](../kernels/dynamic_quant/README.md) | 508 | 9.24e-10 |
| 011 | [MatMul V3](../kernels/mat_mul_v3/README.md) | 148 | 9.247e-05 |
| 012 | [BatchMatMul V3](../kernels/batch_mat_mul_v3/README.md) | 296 | 0.0001137 |
| 013 | [ReLU](../kernels/relu/README.md) | 508 | 0 |
| 014 | [Leaky ReLU](../kernels/leaky_relu/README.md) | 508 | 0 |
| 015 | [ReLU6](../kernels/relu6/README.md) | 508 | 0 |
| 016 | [HardSigmoid](../kernels/hard_sigmoid/README.md) | 508 | 3.974e-08 |
| 017 | [Sigmoid](../kernels/sigmoid/README.md) | 508 | 8.477e-08 |
| 018 | [Swish / SiLU](../kernels/swish/README.md) | 508 | 3.813e-07 |
| 019 | [ELU](../kernels/elu/README.md) | 508 | 4.842e-08 |
| 020 | [CELU](../kernels/celu/README.md) | 508 | 9.722e-08 |
| 021 | [SELU](../kernels/selu/README.md) | 508 | 2.234e-07 |
| 022 | [Softplus](../kernels/softplus/README.md) | 508 | 2.306e-07 |
| 023 | [Softsign](../kernels/softsign/README.md) | 508 | 5.96e-08 |
| 024 | [Mish](../kernels/mish/README.md) | 508 | 6.285e-07 |
| 025 | [FastGELU](../kernels/fast_gelu/README.md) | 508 | 3.673e-07 |
| 026 | [GELU](../kernels/gelu/README.md) | 508 | 3.729e-07 |
| 027 | [Sigmoid Grad](../kernels/sigmoid_grad/README.md) | 508 | 9.112e-08 |
| 028 | [SiLU Grad](../kernels/silu_grad/README.md) | 508 | 1.073e-06 |
| 029 | [MSE Grad V2](../kernels/mse_loss_grad_v2/README.md) | 508 | 3.635e-06 |
| 030 | [Logit](../kernels/logit/README.md) | 508 | 1.057e-06 |
| 031 | [Logit Grad](../kernels/logit_grad/README.md) | 508 | 5.694e-06 |
| 032 | [Modulate](../kernels/modulate/README.md) | 508 | 1.654e-06 |
| 033 | [Foreach Abs](../kernels/foreach_abs/README.md) | 508 | 0 |
| 034 | [Foreach Exp](../kernels/foreach_exp/README.md) | 508 | 2.028e-05 |
| 035 | [Foreach Log](../kernels/foreach_log/README.md) | 508 | 1.23e-07 |
| 036 | [Foreach Sqrt](../kernels/foreach_sqrt/README.md) | 508 | 8.914e-08 |
| 037 | [Foreach Add](../kernels/foreach_add_list/README.md) | 508 | 4.768e-07 |
| 038 | [Foreach Mul](../kernels/foreach_mul_list/README.md) | 508 | 9.537e-07 |
| 039 | [Foreach Div](../kernels/foreach_div_list/README.md) | 508 | 9.535e-07 |
| 040 | [Foreach Maximum](../kernels/foreach_maximum_list/README.md) | 508 | 0 |
| 041 | [Foreach Minimum](../kernels/foreach_minimum_list/README.md) | 508 | 0 |
| 042 | [Foreach Lerp](../kernels/foreach_lerp_scalar/README.md) | 508 | 2.98e-07 |
| 043 | [Foreach AddCMul](../kernels/foreach_addcmul_scalar/README.md) | 508 | 5.737e-07 |
| 044 | [Foreach AddCDiv](../kernels/foreach_addcdiv_scalar/README.md) | 508 | 9.517e-07 |
| 045 | [Foreach Norm](../kernels/foreach_norm/README.md) | 508 | 4.568e-05 |
| 046 | [Softmax V2](../kernels/softmax_v2/README.md) | 508 | 2.194e-07 |
| 047 | [Softmax Grad](../kernels/softmax_grad/README.md) | 508 | 3.718e-07 |
| 048 | [Gemma RMSNorm](../kernels/gemma_rms_norm/README.md) | 508 | 6.104e-05 |
| 049 | [Add + LayerNorm](../kernels/add_layer_norm/README.md) | 508 | 1.719e-05 |
| 050 | [AdaLayerNorm](../kernels/ada_layer_norm/README.md) | 508 | 5.943e-06 |
| 051 | [Scaled Masked Softmax V2](../kernels/scaled_masked_softmax_v2/README.md) | 508 | 1.231e-07 |
| 052 | [Clipped SwiGLU](../kernels/clipped_swiglu/README.md) | 508 | 8.898e-07 |
