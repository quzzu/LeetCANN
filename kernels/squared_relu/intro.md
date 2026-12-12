[← 返回 001 的四版实现](README.md)　/　独立入门示例

这一页保留了最初的单文件程序，使用 4096 元素的 tile 和三个启动模式。主课程使用 kernel.asc 及四个专用入口，两套示例分别运行。

# SquaredReLU · 最后 3 个数写到哪里

给定连续的 FP32 向量，计算 `y[i] = max(x[i], 0)²`。输出与输入等长，分开存放。本题从有限的常规数值开始，不含反向传播。

```text
x = [−3, −0.5, 0, 0.5, 2, 4]
y = [ 0,    0, 0, .25, 4, 16]
```

**先想一下**　如果先平方再取 ReLU，哪几个位置会错？如果最后一块只剩 3 个 FP32 元素，写出一个 32 字节的完整数据块会覆盖多少个额外元素？

[内核与启动函数](squared_relu.asc) · [分块演示与测试](run.py) · [上游规格](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/README.md)

## 第一步　手算数据分配

在本题目录运行 `python run.py --plan --n 8195 --blocks 2`。这里的 block 是一个执行任务，tile 是它一次搬入片上缓冲区 UB 的数据块。每个 tile 最多 4096 个 FP32 元素。

| tile 序号 | block | 元素下标，左闭右开 | 有效长度 | 写回字节数 |
|---|---|---|---:|---:|
| 0 | 0 | [0, 4096) | 4096 | 16384 |
| 1 | 1 | [4096, 8192) | 4096 | 16384 |
| 2 | 0 | [8192, 8195) | 3 | 12 |

设实际启动 B 个 block，序号为 t 的 tile 归 `t % B` 处理。每个 t 只有一个余数，因此不会重写或漏写。最后一个 tile 的有效长度为 `min(4096, n - start)`。向量运算传元素数，单行 [DataCopyPad](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0265.html) 的 blockLen 传字节数。

上面两个问题的答案分别是下标 0、1，以及多写 5 个元素。测试在输出后保留 32 个哨兵值，检查其是否被改动。

## 第二步　每次只改一个变量

| 版本 | 逻辑 block 数 | 输入和输出各自的缓冲份数 | 两个队列合计占用 | 看什么 |
|---|---|---|---:|---|
| v1 | 1 | 1 | 32 KiB | 先跑通搬入、计算、写回 |
| v2 | min(上限, tile 数) | 1 | 32 KiB | 多核分摊能否抵消调度开销 |
| v3 | 同 v2 | 2 | 64 KiB | 多轮迭代时能否重叠搬运与计算 |

三个模式共用一个内核模板。先看 run.py 中的 `variants` 如何分配 block，再看 `leetcann_launch` 如何选择模板。输入队列管理 GM → UB，向量单元依次执行 Relu 和 Mul，输出队列管理 UB → GM。两条向量指令之间有数据依赖。[队列深度](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0137.html)保持为 1，每次 EnQue 后立即 DeQue。双缓冲由 InitBuffer 的份数控制。

**实验**　固定 `--blocks 8`，对比 `--n 32768` 和 `--n 1048576`。前者每个 block 只处理一个 tile，后者每个处理 32 个。哪组更可能受益于双缓冲？用实测结果判断，保留变慢的案例。

## 在 Atlas A3 上运行

目标为已配置驱动、CANN 9.x Toolkit 和对应 PyTorch、torch_npu 的 Linux 环境。此处采用[毕昇独立编译动态库](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.md)与[当前 NPU 流](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/streams.py)，无需构建整套 ops-nn。以下命令从本题目录执行，假设已按安装路径加载 CANN 环境变量。

```bash
npu-smi info
bisheng --version
python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"

mkdir -p build
bisheng -shared squared_relu.asc -o build/squared_relu.so -fPIC --npu-arch=dav-2201 -O2 -std=c++17
python3 run.py --npu --device 0
python3 run.py --npu --bench --blocks 8 --n 32768
python3 run.py --npu --bench --blocks 8 --n 1048576
```

- **精度**　脚本在 CPU 上用 PyTorch 生成参考值并逐元素比较，绝对容差 1e-6、相对容差 1e-5。长度覆盖 0、1、7/8/9、63/64/65、4096 前后及多轮尾块。空输入在 Host 返回。每个变体使用同一份输入，写入前重置输出并同步。
- **计时**　先校验指定长度，再预热 10 次。默认取 5 组、每组 100 次调用的平均耗时中位数。单位为微秒，含 Python 调度和每组结束时的同步。各模式预分配输出。PyTorch 基线为两个算子 clamp_min 和 mul，独立内核走 ctypes 直调，计时不能直接解释为纯设备内核加速比。
- **范围**　`--blocks` 默认 8，可调范围 1–64，仅作为实验参数。它不代表设备的物理核数。该脚本管理同一设备和流上的连续张量，保留引用至同步完成。内核入口不提供任意视图、混合精度或自动微分支持。
- **状态**　已在 CPU 检查数学与切分模型。尚未用毕昇编译或在 A3 执行，暂无性能数据。NPU 模式缺少依赖时会直接报错。

## 第三步　读回 ops-nn

| 读哪里 | 带着什么问题读 |
|---|---|
| [调用样例，第 108–145 行](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/examples/test_aclnn_squared_relu.cpp#L108) | 输入如何构造？aclnn 两阶段接口分别准备和执行什么？ |
| [Host 切分，第 59 行起](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/op_host/squared_relu_tiling.cpp#L59) | 上游如何用元素总数、每块容量和可用 AIV 数量得到 blockDim？ |
| [Kernel 入口，第 30 行起](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/op_kernel/squared_relu.cpp#L30) | 哪个 tiling key 进入 FP32 分支？FP16 和 BF16 又去哪里？ |
| [设备循环，第 84 行起](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/op_kernel/squared_relu.h#L84) | 比较上游连续分配与本题轮转分配。找到两组事件，沿一次读、算、写追踪缓冲区何时可以复用。 |
| [向量计算，第 159 行起](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/activation/squared_relu/op_kernel/squared_relu.h#L159) | 先看 FP32 计算，再向前后找 Cast 和 DataCopyPad。 |

上游这一版以 24 × 1024 个元素为处理单位，使用手动事件和缓冲复用，覆盖更多类型。本题选了较小的 tile 与显式队列，便于单独观察分块和存储开销。扩展到半精度前，先写出输入缓冲、FP32 中间值和输出缓冲各需多少字节。
