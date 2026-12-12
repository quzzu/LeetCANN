# LeetCANN

**52 道 Ascend C 练习 · 208 个内核版本 · Atlas A3 / 910C**

从一次 12 字节的尾块写回开始，逐步练习多核分工、双缓冲、行归约、门控融合和 Cube 矩阵乘法。每道题都有输入约定、手算示例、4 个可单独调用的入口和一份独立的数组参考计算。

[打开交互图解](visual/index.html) · [第一题](kernels/squared_relu/README.md) · [环境与运行](docs/guide.md) · [本机验证记录](docs/verification.md) · [A3 选题索引](docs/a3-index.md)

> **验证范围**　所有 208 个版本已在本地 C++ 功能模型上与 NumPy 对拍。尚未在毕昇编译器和 Atlas A3 硬件上验证。各版代表可以比较的优化思路，性能高低需要实测。

## 打开算子实验室

下载后在浏览器中打开 [visual/index.html](visual/index.html)。这一份文件包含全部 52 题，离线可用，无需启动服务器。直接在 GitHub 阅读仓库时，请先下载 HTML 或解压项目。

[![第 011 题矩阵乘法的交互界面。高亮显示 A 的一行、B 的一列和当前累加项](visual/preview.png)](visual/index.html#011)

- [006 GatherElements](visual/index.html#006)　先选下方的输出，再点上方的输入，查看连线和字节偏移怎样变化。
- [011 MatMul](visual/index.html#011)　点选 C 的任意一格，逐步累加。切换到[核间调度](visual/index.html#011/schedule)，比较 v3 与 v4 的 A 面板装入次数。
- [051 Scaled Masked Softmax](visual/index.html#051)　依次屏蔽三个位置，观察概率如何重新分配。

每题都能切换到四版调度、定位 Ascend C 源码，并在随堂题中检查理解。图中计数来自教学实现的循环逻辑。详见[操作与复现指南](visual/README.md)。

## 先跑一题

在项目根目录执行。第一条只需 Python。后两条需要 NumPy 和支持 `_Float16` 的 C++17 编译器，Windows 用户可按[运行指南](docs/guide.md)配置 Zig。

```bash
python kernels/squared_relu/run.py --plan --n 8195 --blocks 2
python -m pip install -r requirements.txt
python leetcann.py check 001
```

已经在昇腾服务器上配置 CANN 与 torch_npu 时，下面的命令会自动编译缺少的动态库。计时前先校验结果。

```bash
python3 leetcann.py check 001,007,011 --target npu
python3 leetcann.py bench 007 --target npu --shape 1024x1024 --blocks 8
```

## 四版代码如何比较

每个题目目录中的 `kernel.asc` 定义了四个具名设备入口，如 `lc007_v1` 到 `lc007_v4`。52 道题分别实现自己的计算或矩阵语义，共享分块、队列和启动代码。208 按题号和版本统计，调整 block 数、输入尺寸、随机种子或运行平台均不增加计数。第一题另附的三模式入门示例也不重复计算。

| 版本 | [向量与归约](include/vector_tiles.h) | [矩阵乘法](include/cube_tiles.h) |
|---|---|---|
| v1 | 单核按行搬入、计算、写回 | 单核遍历 16×16 输出块 |
| v2 | 多核轮转分配行 | 多核独立计算不同输出块 |
| v3 | 连续分段，对齐时走 DataCopy，逐元素题可跨行合并 | 32×32 输出块，K 步长扩大到 32 |
| v4 | 双缓冲预取，广播题按核缓存权重 | 沿 N 复用完整 A 面板，计算两个相邻输出块 |

## 推荐阅读顺序

- **第一次写 Ascend C**　从 [001](kernels/squared_relu/README.md) 看尾块，再读 [002](kernels/glu/README.md) 和 [003](kernels/swi_glu/README.md)，找出乘法两侧输入的角色变化。
- **关心大模型融合算子**　按 [007](kernels/rms_norm/README.md) → [008](kernels/add_rms_norm/README.md) → [048](kernels/gemma_rms_norm/README.md) 追踪残差、缩放和 rstd，再看 [010](kernels/dynamic_quant/README.md) 的舍入边界。
- **练习 Cube**　先用 [011](kernels/mat_mul_v3/README.md) 的小矩阵检查 L0B 转置和首次累加，再用 [012](kernels/batch_mat_mul_v3/README.md) 验证批次偏移。

## 题单

所有题源来自 [ops-nn 的 4d6a613fb2 快照](https://gitcode.com/cann/ops-nn/tree/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39)。表中“配置”表示上游的 A3 支持标记、二进制配置、内核目录均已找到，共 34 题。“规格”表示该算子有 A3 支持标记，本快照中没有同目录 A3 二进制配置，共 18 题。这些标记仅说明题源。每题都限定了输入布局、数据类型或算子模式，完整产品约束见相应上游文档。

### 01　起步与代表题

| 编号 | 题目与示例 | 练习范围 | 图解与代码 | 题源 |
|---|---|---|---|---|
| 001 | [SquaredReLU](kernels/squared_relu/README.md) | max(a, 0)² | [图解](visual/index.html#001) · [v1–v4](kernels/squared_relu/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/README.md) |
| 002 | [GLU](kernels/glu/README.md) | a × σ(b) | [图解](visual/index.html#002) · [v1–v4](kernels/glu/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/glu/README.md) |
| 003 | [SwiGLU](kernels/swi_glu/README.md) | a × σ(a) × b | [图解](visual/index.html#003) · [v1–v4](kernels/swi_glu/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/swi_glu/README.md) |
| 004 | [GELU × Mul](kernels/gelu_mul/README.md) | GELU_tanh(a) × b | [图解](visual/index.html#004) · [v1–v4](kernels/gelu_mul/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/gelu_mul/README.md) |
| 005 | [MSE Loss V2](kernels/mse_loss_v2/README.md) | (a − b)²，reduction=none | [图解](visual/index.html#005) · [v1–v4](kernels/mse_loss_v2/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/mse_loss_v2/README.md) |
| 006 | [GatherElements V2](kernels/gather_elements_v2/README.md) | y[i,j] = a[i, index[i,j]] | [图解](visual/index.html#006) · [v1–v4](kernels/gather_elements_v2/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/index/gather_elements_v2/README.md) |
| 007 | [RMSNorm](kernels/rms_norm/README.md) | a × b × rsqrt(mean(a²) + 1e-6) | [图解](visual/index.html#007) · [v1–v4](kernels/rms_norm/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/rms_norm/README.md) |
| 008 | [Add + RMSNorm](kernels/add_rms_norm/README.md) | h=a+b，y=h × c × rsqrt(mean(h²)+1e-6) | [图解](visual/index.html#008) · [v1–v4](kernels/add_rms_norm/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/add_rms_norm/README.md) |
| 009 | [LayerNorm V4](kernels/layer_norm_v4/README.md) | (a−μ) × rstd × b + c，ε=1e-5 | [图解](visual/index.html#009) · [v1–v4](kernels/layer_norm_v4/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/layer_norm_v4/README.md) |
| 010 | [DynamicQuant](kernels/dynamic_quant/README.md) | q=roundEven(a/scale)，scale=max(abs(a))/127 | [图解](visual/index.html#010) · [v1–v4](kernels/dynamic_quant/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/quant/dynamic_quant/README.md) |
| 011 | [MatMul V3](kernels/mat_mul_v3/README.md) | C[M,N] = A[M,K] @ B[K,N] | [图解](visual/index.html#011) · [v1–v4](kernels/mat_mul_v3/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/matmul/mat_mul_v3/README.md) |
| 012 | [BatchMatMul V3](kernels/batch_mat_mul_v3/README.md) | C[b] = A[b] @ B[b] | [图解](visual/index.html#012) · [v1–v4](kernels/batch_mat_mul_v3/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/matmul/batch_mat_mul_v3/README.md) |

### 02　激活函数

| 编号 | 题目与示例 | 练习范围 | 图解与代码 | 题源 |
|---|---|---|---|---|
| 013 | [ReLU](kernels/relu/README.md) | max(a,0) | [图解](visual/index.html#013) · [v1–v4](kernels/relu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/relu/README.md) |
| 014 | [Leaky ReLU](kernels/leaky_relu/README.md) | max(a,0)+0.125 × min(a,0) | [图解](visual/index.html#014) · [v1–v4](kernels/leaky_relu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/leaky_relu/README.md) |
| 015 | [ReLU6](kernels/relu6/README.md) | min(6,max(a,0)) | [图解](visual/index.html#015) · [v1–v4](kernels/relu6/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/relu6/README.md) |
| 016 | [HardSigmoid](kernels/hard_sigmoid/README.md) | clip(a/6+0.5,0,1) | [图解](visual/index.html#016) · [v1–v4](kernels/hard_sigmoid/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/hard_sigmoid/README.md) |
| 017 | [Sigmoid](kernels/sigmoid/README.md) | σ(a) = 1/(1+exp(−a)) | [图解](visual/index.html#017) · [v1–v4](kernels/sigmoid/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/sigmoid/README.md) |
| 018 | [Swish / SiLU](kernels/swish/README.md) | a × σ(a)，scale=1 | [图解](visual/index.html#018) · [v1–v4](kernels/swish/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/swish/README.md) |
| 019 | [ELU](kernels/elu/README.md) | max(a,0)+min(exp(a)−1,0) | [图解](visual/index.html#019) · [v1–v4](kernels/elu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/elu/README.md) |
| 020 | [CELU](kernels/celu/README.md) | max(a,0)+2 × (exp(min(a,0)/2)−1) | [图解](visual/index.html#020) · [v1–v4](kernels/celu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/celu/README.md) |
| 021 | [SELU](kernels/selu/README.md) | λ × [max(a,0)+α × (exp(min(a,0))−1)] | [图解](visual/index.html#021) · [v1–v4](kernels/selu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/selu/README.md) |
| 022 | [Softplus](kernels/softplus/README.md) | log(1+exp(a)) | [图解](visual/index.html#022) · [v1–v4](kernels/softplus/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/softplus/README.md) |
| 023 | [Softsign](kernels/softsign/README.md) | a / (1+abs(a)) | [图解](visual/index.html#023) · [v1–v4](kernels/softsign/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/softsign/README.md) |
| 024 | [Mish](kernels/mish/README.md) | a × tanh(softplus(a)) | [图解](visual/index.html#024) · [v1–v4](kernels/mish/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/mish/README.md) |
| 025 | [FastGELU](kernels/fast_gelu/README.md) | a × σ(1.702a) | [图解](visual/index.html#025) · [v1–v4](kernels/fast_gelu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/fast_gelu/README.md) |
| 026 | [GELU](kernels/gelu/README.md) | 0.5a × (1+tanh(√(2/π) × (a+0.044715a³))) | [图解](visual/index.html#026) · [v1–v4](kernels/gelu/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/gelu/README.md) |

### 03　反向传播与特征调制

| 编号 | 题目与示例 | 练习范围 | 图解与代码 | 题源 |
|---|---|---|---|---|
| 027 | [Sigmoid Grad](kernels/sigmoid_grad/README.md) | b × a × (1−a)，a 为前向输出 | [图解](visual/index.html#027) · [v1–v4](kernels/sigmoid_grad/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/sigmoid_grad/README.md) |
| 028 | [SiLU Grad](kernels/silu_grad/README.md) | b × σ(a) × [1+a × (1−σ(a))] | [图解](visual/index.html#028) · [v1–v4](kernels/silu_grad/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/silu_grad/README.md) |
| 029 | [MSE Grad V2](kernels/mse_loss_grad_v2/README.md) | 2 × (a−b) × c，reduction=none | [图解](visual/index.html#029) · [v1–v4](kernels/mse_loss_grad_v2/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/mse_loss_grad_v2/README.md) |
| 030 | [Logit](kernels/logit/README.md) | log(z/(1−z))，z=clip(a,0.01,0.99) | [图解](visual/index.html#030) · [v1–v4](kernels/logit/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/logit/README.md) |
| 031 | [Logit Grad](kernels/logit_grad/README.md) | b / (a × (1−a))，0.05 ≤ a ≤ 0.95 | [图解](visual/index.html#031) · [v1–v4](kernels/logit_grad/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/loss/logit_grad/README.md) |
| 032 | [Modulate](kernels/modulate/README.md) | a × (1+b) + c | [图解](visual/index.html#032) · [v1–v4](kernels/modulate/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/vfusion/modulate/README.md) |

### 04　等长张量列表

| 编号 | 题目与示例 | 练习范围 | 图解与代码 | 题源 |
|---|---|---|---|---|
| 033 | [Foreach Abs](kernels/foreach_abs/README.md) | abs(a) | [图解](visual/index.html#033) · [v1–v4](kernels/foreach_abs/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_abs/README.md) |
| 034 | [Foreach Exp](kernels/foreach_exp/README.md) | exp(a) | [图解](visual/index.html#034) · [v1–v4](kernels/foreach_exp/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_exp/README.md) |
| 035 | [Foreach Log](kernels/foreach_log/README.md) | ln(a)，a>0 | [图解](visual/index.html#035) · [v1–v4](kernels/foreach_log/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_log/README.md) |
| 036 | [Foreach Sqrt](kernels/foreach_sqrt/README.md) | √a，a≥0 | [图解](visual/index.html#036) · [v1–v4](kernels/foreach_sqrt/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_sqrt/README.md) |
| 037 | [Foreach Add](kernels/foreach_add_list/README.md) | a + b，alpha=1 | [图解](visual/index.html#037) · [v1–v4](kernels/foreach_add_list/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_add_list/README.md) |
| 038 | [Foreach Mul](kernels/foreach_mul_list/README.md) | a × b | [图解](visual/index.html#038) · [v1–v4](kernels/foreach_mul_list/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_mul_list/README.md) |
| 039 | [Foreach Div](kernels/foreach_div_list/README.md) | a / b，b>0 | [图解](visual/index.html#039) · [v1–v4](kernels/foreach_div_list/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_div_list/README.md) |
| 040 | [Foreach Maximum](kernels/foreach_maximum_list/README.md) | max(a,b) | [图解](visual/index.html#040) · [v1–v4](kernels/foreach_maximum_list/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_maximum_list/README.md) |
| 041 | [Foreach Minimum](kernels/foreach_minimum_list/README.md) | min(a,b) | [图解](visual/index.html#041) · [v1–v4](kernels/foreach_minimum_list/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_minimum_list/README.md) |
| 042 | [Foreach Lerp](kernels/foreach_lerp_scalar/README.md) | a + 0.25 × (b−a) | [图解](visual/index.html#042) · [v1–v4](kernels/foreach_lerp_scalar/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_lerp_scalar/README.md) |
| 043 | [Foreach AddCMul](kernels/foreach_addcmul_scalar/README.md) | a + 0.5 × b × c | [图解](visual/index.html#043) · [v1–v4](kernels/foreach_addcmul_scalar/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_addcmul_scalar/README.md) |
| 044 | [Foreach AddCDiv](kernels/foreach_addcdiv_scalar/README.md) | a + 0.5 × b / c，c>0 | [图解](visual/index.html#044) · [v1–v4](kernels/foreach_addcdiv_scalar/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_addcdiv_scalar/README.md) |
| 045 | [Foreach Norm](kernels/foreach_norm/README.md) | √sum(a²)，每个列表元素分别求 L2 范数 | [图解](visual/index.html#045) · [v1–v4](kernels/foreach_norm/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/foreach/foreach_norm/README.md) |

### 05　行归约与融合

| 编号 | 题目与示例 | 练习范围 | 图解与代码 | 题源 |
|---|---|---|---|---|
| 046 | [Softmax V2](kernels/softmax_v2/README.md) | exp(a−max(a)) / sum(exp(a−max(a))) | [图解](visual/index.html#046) · [v1–v4](kernels/softmax_v2/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/softmax_v2/README.md) |
| 047 | [Softmax Grad](kernels/softmax_grad/README.md) | a × (b − sum(a × b))，a 是概率 | [图解](visual/index.html#047) · [v1–v4](kernels/softmax_grad/kernel.asc) | [规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/softmax_grad/README.md) |
| 048 | [Gemma RMSNorm](kernels/gemma_rms_norm/README.md) | a × (1+b) × rsqrt(mean(a²)+1e-6) | [图解](visual/index.html#048) · [v1–v4](kernels/gemma_rms_norm/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/gemma_rms_norm/README.md) |
| 049 | [Add + LayerNorm](kernels/add_layer_norm/README.md) | h=a+b，y=(h−μ) × rstd × c + d，ε=1e-5 | [图解](visual/index.html#049) · [v1–v4](kernels/add_layer_norm/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/add_layer_norm/README.md) |
| 050 | [AdaLayerNorm](kernels/ada_layer_norm/README.md) | (a−μ) × rstd × (1+b) + c，ε=1e-5 | [图解](visual/index.html#050) · [v1–v4](kernels/ada_layer_norm/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/norm/ada_layer_norm/README.md) |
| 051 | [Scaled Masked Softmax V2](kernels/scaled_masked_softmax_v2/README.md) | softmax(0.5 × a + b)，b 为预展开的加性掩码 | [图解](visual/index.html#051) · [v1–v4](kernels/scaled_masked_softmax_v2/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/vfusion/scaled_masked_softmax_v2/README.md) |
| 052 | [Clipped SwiGLU](kernels/clipped_swiglu/README.md) | z=min(a,2)，y=z × σ(1.702z) × (clip(b,−2,2)+1) | [图解](visual/index.html#052) · [v1–v4](kernels/clipped_swiglu/kernel.asc) | [配置](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/clipped_swiglu/README.md) |

## 项目结构

| 路径 | 用途 |
|---|---|
| [visual](visual/README.md) | 交互图解、调度对比、离线打包和浏览器测试 |
| [catalog.json](catalog.json) | 题号、来源、输入布局和输出类型 |
| [kernels](kernels) | 每题的 README 和四个设备入口 |
| [include](include) | 向量数学、搬运调度、Cube 分块和启动接口 |
| [lab/reference.py](lab/reference.py) | 全部 52 题的参考计算与输入构造 |
| [lab/check.py](lab/check.py) | 精度、保护区、同步、可选 PyTorch 基线与计时 |
| [tests/host](tests/host) | 可移植的 C++ 功能模型 |
| [tools/index_ops.py](tools/index_ops.py) | 用指定的 ops-nn 快照重建选题索引 |
| [tools/verify_a3.sh](tools/verify_a3.sh) | 在 A3 服务器上分题验证并保存日志 |

## 来源

项目借鉴 [LeetCUDA 的 ReLU 多版本实现](https://github.com/xlite-dev/LeetCUDA/blob/main/kernels/relu/relu.cu)和[配套测试](https://github.com/xlite-dev/LeetCUDA/blob/main/kernels/relu/relu.py)的学习方式。算子定义来自 [CANN ops-nn](https://gitcode.com/cann/ops-nn)。Cube 路径参考了 [asc-devkit 的基础矩阵 API 示例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/00_introduction/02_matrix/matmul_basic_api)。

交互图解参考了 [Learn AI Visually 的矩阵分块课](https://learnaivisually.com/tracks/gpu-cuda/tiling-matmul)中点选矩阵、逐步追踪计算的教学方式。图形和交互使用本项目的算子定义与调度逻辑绘制。

本项目没有打包上游仓库。上游各自的许可见 [LeetCUDA](https://github.com/xlite-dev/LeetCUDA/blob/main/LICENSE)、[ops-nn](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/LICENSE) 和 [asc-devkit](https://gitcode.com/cann/asc-devkit/blob/master/LICENSE)。本教学项目暂未指定对外发布许可。
