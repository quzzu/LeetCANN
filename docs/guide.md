[← 题单](../README.md) · [验证记录](verification.md)

# 运行与实验指南

## 先看计算过程

在浏览器中打开 [52 题交互图解](../visual/index.html)。在“核间调度”中选好尺寸和核数上限，切换到“Ascend C 源码”后可复制使用相同配置的验证命令。命令使用脚本生成的测试数据。离线使用和重建步骤见[图解指南](../visual/README.md)。

## 本机功能验证

使用 Python 3.9+、NumPy、支持 C++17 和 `_Float16` 的编译器。所有命令均在项目根目录执行。建议使用独立 Python 环境。

**Linux**　可将 CXX 指向支持半精度类型的 Clang 或 GCC。默认调用 c++。

```bash
python3 -m pip install -r requirements.txt
export CXX=clang++
python3 leetcann.py list
python3 leetcann.py check all --extended --json cpu-report.json
python3 -m unittest discover -s tests -v
```

**Windows PowerShell**　题单输出到管道或文件时使用 UTF-8，以保留公式中的上下标和数学符号。本次验证通过 Zig 0.14.1 提供的 Clang 编译。以下命令通过 Python 包找到编译器。

```powershell
python -m pip install -r requirements.txt ziglang==0.14.1
$env:ZIG_EXE = python -c "from pathlib import Path; import ziglang; print(Path(ziglang.__file__).parent / 'zig.exe')"
python leetcann.py check 001
python leetcann.py check all --extended --json cpu-report.json
python -m unittest discover -s tests -v
```

`LC_HOST_TEST` 仅在 CPU 构建时定义。编译器会直接包含选定的 kernel.asc 和公共头文件。模型用宿主 C++ 函数实现所需 API，以同步顺序执行不同 block。它检查队列容量、数据搬运、矩阵分形、转置和数学结果。它不会模拟设备指令舍入、流水冲突、DMA 实际时序或编译器资源分配。CPU 模式不提供性能排名。

## 在 Atlas A3 上构建

目标环境为有驱动、CANN Toolkit 的 Linux 主机，建议从支持 [LocalMemAllocator 与基础 Cube 示例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/00_introduction/02_matrix/matmul_basic_api)的 CANN 9.1 或更高版本开始。加载已安装版本的环境脚本，配好匹配的 torch、torch_npu 与 NumPy。编译采用[毕昇的 .asc 共享库方式](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.md)。上游 [ops-nn 构建说明](https://gitcode.com/cann/ops-nn/blob/4d6a613fb2655f4ea08a6f28081786a8cbd4dc39/docs/zh/install/compile.md)中的产品名是 ascend910_93。本项目的毕昇架构参数为 dav-2201。

```bash
npu-smi info
bisheng --version
python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"
python3 leetcann.py build 001 --target npu --dry-run
python3 leetcann.py check 001 --target npu --device 0
python3 leetcann.py check 007-012 --target npu --extended
bash tools/verify_a3.sh
```

最后一条命令按题启动独立进程，在 build 下保留每题日志和成功题目的 JSON。某一题失败时脚本继续执行其余题目，汇总后返回非零退出码。可用 `DEVICE=1 bash tools/verify_a3.sh 007 011` 指定设备与题号。

**构建缓存**　默认自动编译。CPU 将所选题目编成一个库，NPU 每题独立编译。源码、公共头文件和编译参数都参与缓存文件名计算。更换编译器或 CANN 版本后可加 `--rebuild`。没有可用设备时 `--target npu` 会失败。

## 选择题目和实验

| 目标 | 命令 |
|---|---|
| 查题目 | `python leetcann.py list 001-012` |
| 单题单版 | `python leetcann.py check rms_norm --version 4 --blocks 3` |
| 向量尾行 | `python leetcann.py check 1,7,46 --shape 33x257` |
| 多批次 | `python leetcann.py check 012 --shape 3x64x96x128` |
| 换输入并导出结果 | `python leetcann.py check all --seed 42 --extended --json checks.json` |
| 四版计时 | `python3 leetcann.py bench 003 --target npu --shape 512x768 --iters 100` |
| 加上 PyTorch 表达式 | `python3 leetcann.py bench 007 --target npu --eager --json times.json` |

`--blocks` 取 1–64，默认 8，代表逻辑 block 上限。实际数量还受工作块总数限制。v1 始终单核。`--extended` 额外测试 1、3 与所选上限。形状参数对向量题为 R×D，对 Cube 题为批次×M×K×N。检查模式使用多组尺寸，指定 `--shape` 后只测一组。

## 数据布局

- **Flat**　各输入矩阵逐个展平存放。矩阵 R×D 的列数 D 取 1–1024，行数 R 取 1–65536。v3、v4 可跨行合并。Foreach 题将等长、连续的列表成员打包，每个成员一行。
- **Rows**　每个工作块处理一整行。只读的共享向量追加在输入数据之后。v4 每个 block 只需搬入一次共享向量。以 049 为例，布局为 a[R,D]、b[R,D]、γ[D]、β[D]。
- **Gate**　输入为 [R,2D]，每一行包含两段各长 D 的向量。输出为 [R,D]。命令行中的列数为 D。
- **Cube**　A 和 B 连续存放，元素为 FP16。输出 C 为 FP32。批次 1–32，M、N 最高为 2048，M 和 K 必须按 32 对齐，N 按 64 对齐，K 最大 256。第 011 题批次固定为 1。没有实现 K 尾块、转置、偏置和非连续输入。
- **特殊输入**　006 的索引先转成 uint32 字节偏移。051 在主机展开加性掩码，每行至少保留一个有效值。这些转换不计入内核计时。
- **输出**　主结果在前，随后为可选残差矩阵、rstd 和 mean。010 的 N=R×D 个 INT8 码占前 N 个字节，scale 按 FP32 存放在第 4N 字节起，间隔填入哨兵值。045 只输出 R 个范数。

这些是练习用的打包接口。直接用 ctypes 传入任意张量不会自动检查设备、类型、容量或索引界限。请通过 [make_case](../lab/reference.py) 生成匹配数据。矩阵和超大向量数据可能占用大量主机内存，尤其是 FP64 参考计算。

## 如何判断结果

参考公式由 NumPy 独立计算，常规浮点输入提升到 FP64。向量题绝对容差 2e-5、相对容差 2e-4，矩阵题分别为 2e-3、5e-4。所有返回平面逐元素检查。每次调用前重置输出，前后各 64 个 FP32 哨兵检测越界，另检查输入未被改动。测试覆盖有限输入和指定的边界值，未覆盖所有异常数值。

010 单独规定量化顺序。先把 scale 四舍五入到 FP32，再以 FP32 计算倒数和乘积，最后就近取整，半整数取偶数。码值要求完全一致，scale 与高精度参考比较。零行的 scale 约定为 1。完整的数值转换规则参见 [Ascend C Cast 文档](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0073.html)。

## 如何读计时

计时前检查同一尺寸下的输出。每版预热 10 次，同步后测 5 组，默认每组 50 次调用，记录每组平均耗时的中位数，单位为微秒。计时包含 Python 调度、提交及组末同步，输入生成、打包和结果回读均排除在计时外。结果会随 block 数和数据大小变化。报告性能时请附设备型号、驱动、CANN、torch_npu、输入形状和原始 JSON。

`--eager` 可选。它会在设备上单独运行等价 PyTorch 表达式，检查后再计时，包含框架的临时分配开销。Cube 基线为 FP16 矩阵乘后转 FP32，输出舍入与直接写出 FP32 存在差异，因此单独使用基线精度检查。框架算子覆盖随版本变化。精确的设备耗时还需在目标机器上进行性能分析。
