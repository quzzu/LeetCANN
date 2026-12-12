[题单](../README.md) · [打开算子实验室](index.html) · [设备端运行指南](../docs/guide.md)

# LeetCANN 算子实验室

52 题共 180 个计算步骤。每题都有可修改的输入、四版内核调度图、Ascend C 源码和一道随堂题。下载后用浏览器打开 [index.html](index.html) 即可离线使用。可以单独拷走这一份 HTML。只有点击 ops-nn 链接时才需要联网。

## 从一个输出追到一行代码

1. 打开 [011 MatMul](index.html#011)，点 C 的中心格。行列从 0 开始计数。输入分别选中 A 的第 1 行和 B 的第 1 列。点击下一步，观察累加器从 −3 到 0，再到 2。把 B[1,1] 从 3 改为 4，最终结果会变成 3。
2. 打开[核间调度](index.html#011/schedule)，保持 K=96。v3 每个输出块需要三次装入 A 的分块，共 24 次。v4 为两个相邻输出块共享完整 A 面板，共 4 次。点任务号可追踪具体输出条带。图中的每个小格表示 16×16 个元素。
3. 切换到[源码](index.html#011/code)。选择 v4，先找高亮的设备入口，再点 `cube_tiles.h` 查看 A 面板装入的位置。页面底部的命令保留了调度页的尺寸、核数上限和版本。请在已配置 CANN 的 A3 主机上从项目根目录运行。命令生成新的测试数据。
4. 回答“想一想”，再点“标记学会”。学习进度保存在浏览器本地。禁用本地存储或移动离线文件后，进度可能无法恢复。

## 其他实验

| 入口 | 操作 | 值得观察的现象 |
|---|---|---|
| [001 SquaredReLU](index.html#001) | 在负半轴拖动曲线，接着移动到 2 | 先截断再平方，顺序会影响负输入 |
| [003 SwiGLU](index.html#003) | 点击一列，交换 a、b 的输入值 | 只有左侧分量用于计算 SiLU |
| [006 GatherElements](index.html#006) | 先点输出，再点输入，随后播放 | 相同的输入可以服务多个输出，索引乘 4 得到行内字节偏移 |
| [008 Add + RMSNorm](index.html#008) | 把同一列的 b 调成 −a | 残差和变为 0，整行 rstd 随之变化 |
| [010 DynamicQuant](index.html#010) | 保持绝对值上界 127，分别输入 1.5 和 2.5 | 两种输入都量化成整数 2 |
| [012 BatchMatMul](index.html#012) | 在两批之间切换，修改其中一批 | 批次之间的输入相互独立 |
| [045 Foreach Norm](index.html#045) | 将四个输入改为 3、4、0、0 | 输出为单个标量 5 |
| [047 Softmax Grad](index.html#047) | 修改一列的概率，留意其余列 | 页面按比例调整其余概率，使整行之和为 1 |
| [051 Scaled Masked Softmax](index.html#051) | 只保留一个位置，其余位置全部屏蔽 | 被屏蔽的位置按负无穷处理。唯一有效位置获得全部概率 |

按 `/` 搜索题号或名称，按回车进入第一项。方向键左右切换步骤，焦点在滑块上时调整数值。点击步骤、进度条、时间线或任务号可以跳转。播放速度可在 0.5、1、1.5、2 倍之间切换。刷新后恢复该题的默认输入。

## 读图范围

- 计算演示采用小样本。函数曲线的横坐标是输入，橙色点指向最终输出。中间步骤可显示当前变换的虚线。归约图中紫色表示输入，绿色跟随图例显示输出或中间量。柱底的标签始终给出最终结果。
- 数学运算使用 JavaScript 数值，显示值经过舍入。DynamicQuant 在缩放和取整前显式模拟 FP32。页面中的 FP16、FP32、INT8 标签指设备端的数据类型。辅助输出可在计算步骤和题目说明中查看。
- 核间调度独立设置尺寸。任务号和核编号从 0 开始，B0 表示逻辑 block 0。每列表示一组调度操作。双缓冲图将有机会重叠的操作放在同一列。比较图中的计数取自教学实现的循环与分支。硬件利用率、真实时序和加速比需要在 A3 上测量。
- 超链接格式为 `index.html#题号`、`index.html#题号/schedule` 或 `index.html#题号/code`。链接只保存题号和页签。

## 重建与测试

从项目根目录执行。重建只需 Python 标准库。计算测试另需 NumPy 和 Node.js，调度测试只需 Node.js。

```bash
python3 visual/build.py
python3 visual/test_math.py
node visual/test_schedule.cjs
```

可选的浏览器测试需要 `playwright-core` 和本地 Chrome 或 Chromium。下面的示例使用 Linux 路径。安装工具时请将其保存在项目目录外。

```bash
TEST_DIR=$(mktemp -d)
npm install --prefix "$TEST_DIR" playwright-core
NODE_PATH="$TEST_DIR/node_modules" CHROME_BIN=/usr/bin/google-chrome node visual/test_browser.cjs
```

| 检查 | 本次覆盖范围 |
|---|---|
| [计算](test_math.py) | 全部 52 题各 9 组，共 468 组主输出与 NumPy 参考结果对照 |
| [调度](test_schedule.cjs) | 208 个版本共 33,792 组配置，检查分核、流水顺序、搬运计数、Cube 的 K 维覆盖和输出写回 |
| [浏览器](test_browser.cjs) | Chrome 1440、375 和 320 像素宽度下逐题检查演示、答题、调度、源码、流水图行号和标注位置，再测试搜索、连线、切批、屏蔽、拖动、播放和进度恢复 |

[构建脚本](build.py) 把 [页面源文件](src)、[题单](../catalog.json)、各题的 README、kernel.asc 和 [公共头文件](../include) 打包进单个 HTML。更新题目或源码后重新运行构建脚本。直接修改生成的 HTML 会在下次构建时被覆盖。
