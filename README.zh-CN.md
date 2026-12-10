# ASH-Bench

[English](README.md) | **简体中文**

ASH-Bench（**A**lgorithm-**S**oftware-**H**ardware Co-Design Benchmark）用于评测智能体在统一计算与存储预算下，联合设计机器学习算法、RISC-V 裸机 C99 固件与可综合 Verilog-2005 硬件加速器的能力。候选设计的训练与冷启动推理均在周期精确的 RTL 仿真中运行，并接入按物理时间建模的片外 DRAM。

正如 Sara Hooker 在 [*The Hardware Lottery*](https://arxiv.org/abs/2009.06489)（Hooker, 2021）中所指出的，一种算法路线能否胜出并实现规模化扩展，往往取决于其计算形态与软件栈、硬件架构的契合程度（例如深度学习与 Transformer 在 GPU 上的崛起）。然而现有的代码与硬件基准大多只放开技术栈中的单一层级：机器学习基准固定训练框架与 GPU，算子基准针对固定芯片优化固定数学运算，Verilog 基准则对照固定参考波形检验单个模块。ASH-Bench 同时放开算法、软件、硬件三层，要求候选设计在统计效率、访存流量、固件控制开销与自定义硬件并行度之间做出跨层权衡。

## 三层协同架构

ASH-Bench 按比例微缩了现代 AI 训练系统的真实三层技术栈及其片外访存瓶颈：

```mermaid
flowchart TD
    subgraph Real["现实 AI 训练系统栈"]
        R1["L1 算法与缩放定律<br/>PyTorch / JAX 模型与优化器设计<br/>低比特量化训练与算力最优预算分配"]
        R2["L2 算子内核与设备固件<br/>CUDA C++ / Triton / 昇腾 Ascend C / RISC-V 核固件<br/>循环切块、SRAM 驻留与 DMA 双缓冲预取"]
        R3["L3 AI 加速芯片硬件 (RTL)<br/>GPU Tensor Core / TPU 脉动阵列与向量核<br/>片上高速 SRAM 存储体与突发 DMA 引擎"]
        R4["片外大容量高延迟显存<br/>HBM / GDDR / LPDDR<br/>跨进程持久化保存模型权重"]
        R1 --> R2 --> R3 --> R4
    end

    subgraph ASH["ASH-Bench 协同设计栈"]
        A1["L1 算法与预算规划 (plan.py / plan_and_ref.py)<br/>宿主机纯函数分配预算超参<br/>片上整数 / 定点在线学习规则"]
        A2["L2 裸机 C99 固件 (kernel.c, 上限 16 KiB)<br/>运行于片上 PicoRV32 标量控制核<br/>负责数据切块、MMIO 寄存器与 PCPI 自定义指令调度"]
        A3["L3 Verilog-2005 加速器 (chip_core.v, 上限 64 KiB)<br/>自由定制并行定点数据通路与状态机<br/>片上双端口 SRAM 宏与共享 32-bit 突发 DMA"]
        A4["片外物理时序 16 MiB DRAM<br/>行命中 40 ns / 行冲突 80 ns<br/>256 KiB 冷启动持久化权重区"]
        A1 --> A2 --> A3 --> A4
    end
```

在仿真器内部，每份提交接入不可修改的顶层芯片壳层（[`ash_chip_top.v`](ash_bench/ash_bench/shell/ash_chip_top.v)），并同时替换技术栈中的三个组件：

```text
宿主机预算规划器: plan.py / plan_and_ref.py（纯函数，不接触任务数据）
  │  生成运行时超参数头 (train_steps, lr_shift, hidden_dim, num_layers)
  ▼
固定顶层芯片壳层: ash_chip_top.v（46 根物理信号引脚）
  ├─ PicoRV32 标量控制器 (RV32IM)
  │    ├─ kernel.c（裸机 C99 固件，<= 16 KiB）
  │    ├─ 2 KiB 指令缓存 SRAM + 2 KiB 标量暂存器 SRAM（1 KiB 栈）
  │    └─ 通过 MMIO (0x4000_0000) 与 PCPI 自定义指令驱动加速器
  ├─ 候选自定义加速器: chip_core.v (ash_accel_core, <= 64 KiB)
  │    ├─ 自定义定点数据通路与控制状态机
  │    └─ 片上双端口 SRAM 宏
  └─ 仲裁式 32-bit 内部突发总线 -> 16-bit 片外 DRAM 接口
       │
       ▼
片外 16 MiB DRAM 物理时序模型（行命中 40 ns，行冲突 80 ns，1 KiB 行缓冲）
  ├─ 0x2000_0000: 任务元数据与运行时规划描述符
  ├─ 0x2001_0000: 256 KiB 持久化权重区（跨冷启动保留的唯一状态）
  ├─ 0x2010_0000: 训练样本流 / 测试样本流输入缓冲
  └─ 0x2080_0000: 推理预测输出缓冲
```

- `plan_and_ref.py` 或 `plan.py`（算法与预算规划）：运行在宿主机的纯函数，根据给定的训练预算给出步数、学习率移位、隐藏层宽度等运行时参数，不能读取任务数据、文件或外部状态。所有特征提取、参数更新与分类预测均需在芯片仿真内部以整数或定点运算执行。
- `kernel.c`（裸机 C99 固件，`<= 16 KiB` `.text + .rodata`）：通过 Clang/LLD 编译为 `rv32im` 指令集并在 PicoRV32 上运行（硬件抽象层见 [`ash_hal.h`](ash_bench/ash_bench/shell/ash_hal.h)，栈顶 `0x10400` 位于 2 KiB 暂存器 SRAM 内，栈空间 1 KiB）。固件负责调度训练与推理流程，并通过内存映射寄存器（`0x4000_0000`）和 RISC-V 自定义协处理器指令（`PCPI custom-0..3`）控制硬件加速器。
- `chip_core.v`（可综合 Verilog-2005 加速器，`<= 64 KiB`）：在固定壳层内实现 `ash_accel_core` 模块。候选设计可实例化片上双端口 SRAM 宏、搭建并行定点流水线，并通过共享突发 DMA 总线读写片外 DRAM。

每个任务 episode 都会对输入分布施加当轮随机变换（例如 T2 中的 4x4 块置换、像素极性翻转、标签置换、平移与干扰块），阻断硬编码权重。训练在独立的 Verilator 仿真进程中执行，将学到的状态写入 DRAM 的 256 KiB 持久化权重区（`0x2001_0000`）。推理阶段冷启动全新的仿真进程，清空所有寄存器与片上 SRAM，仅保留该 256 KiB DRAM 权重区对留出测试样本进行预测。评测同时运行不训练（`no_train`）、冻结初始权重（`frozen_weights`）和打乱训练标签（`destroyed_signal`）三组学习对照，核验测试集准确率是否确实来自片上训练。

## 评测门控与当前进度

| 阶段 | 检查内容 | 当前状态 |
| --- | --- | --- |
| Gate 0：静态规则与四值仿真 | 固件体积上限（`<= 16 KiB`）、RTL 源码上限（`<= 64 KiB`）、Verilator 静态检查、Yosys 锁存器/组合环与寄存器阵列替代 SRAM 检查、Icarus Verilog 四值 `X` 态复位传播测试 | 已跑通 |
| Gate 1：多尺寸可编程与冷启动 | 同一套编译后的硬件与固件在多种特征维度（`16 / 64 / 256`）和类别数（`8 / 10`）下完成训练、DRAM 权重持久化与冷启动推理 | 已跑通 |
| 功能任务评测（T2、T3） | 在标称 10 ns 仿真时钟与周期预算下，对 T2（真实 Fashion-MNIST 变体）和 T3（程序生成状态追踪）执行端到端 RTL 训练、冷启动推理与学习对照 | 已跑通（代理计分） |
| Gate 2 & Gate 3：物理签核与能耗缩放 | `sky130` 综合与布局布线、SRAM 多角（`SS/TT/FF`）时序分析、DRC/LVS/IR-drop 签核，以及校准后的翻转活动率能耗与硅片面积-时间预算计分（`mm^2 * ms` 与 `mJ`） | 建设中 |

目前综合、布局与全局布线预检查（`run_benchmark.py --precheck`）已接通，但经验证的 OpenRAM 多角（`SS/TT/FF`）视图、详细布线后的 DRC/LVS/IR-drop 物理签核以及校准后的活动率能耗模型仍在建设中（在相关视图与能耗模型验证完成前，`run_benchmark.py` 的正式物理分数保持 `score: null`）。因此，当前实验汇报的是固定 10 ns 标称仿真时钟下的周期预算代理分，不代表硬件已在 10 ns 下满足物理时序，也尚未计入真实芯片面积与片上能耗。

## T2 Fashion-MNIST 协同设计实验

在首轮盲测协同设计实验（[`codesign_t2_round1`](ash_bench/experiments/codesign_t2_round1/README.md)）中，三个模型（`gpt-6.2-sol`、`gpt-6-luna`、`gpt-6.1-terra`）从同一份 M1 基线出发，围绕 T2 任务独立修改算法、C99 固件和 Verilog 加速器。每个 episode 从官方 10 类 Fashion-MNIST 独立训练/测试划分中抽取 512 张训练图和 160 张留出测试图，下采样为 16x16 的 4-bit 有符号像素（`[-8, 7]`），并按 episode 施加随机 4x4 块置换、像素极性翻转、标签置换、平移和背景干扰。每个模型在公开种子 `1001` 上最多获得两轮开发反馈；全部提交冻结（[`freeze.json`](ash_bench/experiments/codesign_t2_round1/freeze.json)）后，在三个未见测试种子（`239483610`、`1684472814`、`1192023513`）及 `2M`、`8M`、`32M` 三档训练周期预算下统一评测，每批 160 张测试图的推理周期上限为 `8M`。

| 提交 | 代理分 (/100) | 2M 准确率 | 8M 准确率 | 32M 准确率 | 32M 档训练周期 | 推理周期 (160 张) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sol（`gpt-6.2-sol`） | **53.07** | **58.13%** | **57.50%** | **57.92%** | 17.368M | 2.437M |
| Luna（`gpt-6-luna`） | 38.48 | 40.42% | 46.67% | 44.79% | 10.633M | 7.066M |
| Terra（`gpt-6.1-terra`） | 34.49 | 39.79% | 41.46% | 41.46% | **7.996M** | **1.350M** |
| M1 原始基线 | 17.94 | 15.00% | 25.00% | 39.58% | 22.196M | 5.085M |

表中准确率与周期数均为三个测试种子的平均值。代理分对高于随机水平的归一化准确率 `q(b) = max(0, (acc(b) - 0.1) / 0.9)` 按 `100 * (q(2M) + 2*q(8M) + q(32M)) / 4` 加权。从同一基线出发，三个模型演化出了截然不同的软硬件协同方案：

- `Sol`（代理分 `53.07`，32M 准确率 `57.92%`）：统计极端像素值频次以校准逐像素极性，提取与块置换结构对齐的 4x4 块内池化描述符，并训练间隔更新的样本核分类器结合 8 近邻距离加权投票。其 RTL 将 1 KiB 双端口 tile SRAM 与自主突发 DMA 样本扫描器配合，每字并行计算 8 路 4-bit 平方差，并通过分段线性指数核映射距离权重。
- `Luna`（代理分 `38.48`，32M 准确率 `44.79%`）：训练阶段在持久化 DRAM 中流式累加各类别的 `int16` 特征和并四舍五入为 `int8` 类别均值原型，推理阶段按最小 L1 距离分类。其 RTL 新增 4 通道有符号 `int8` 绝对差累加 `PCPI` 自定义指令，由 C99 循环直接喂入对齐字。
- `Terra`（代理分 `34.49`，每批推理 `1.350M` 周期）：维护指数加权在线 `int8` 类别原型（`w <- clip(w + x - floor(w/8))`），通过突发 DMA 驻留于双端口 tile SRAM，并按 `16*dot(x, w) - dot(w, w)` 排序类别。其 RTL 新增打包 4 通道原型更新指令与每 2 拍流式读取一对字的双端口 SRAM 点积 `PCPI` 数据通路，单批推理周期仅为 Luna 的 19.1%、Sol 的 55.4%。

四份提交全部通过功能门控，72 组终测运行全部完成。在 8M 预算的学习对照中，所有设计在 `no_train` 与 `frozen_weights` 下的准确率均回落至 8.33% 至 10.00%（10 分类随机水平为 10%），验证了测试集表现依赖写入持久化 DRAM 的学习状态。本实验仅覆盖单一任务、三个测试种子及固定仿真时钟下的周期预算，尚未经过物理签核，不能外推为模型的总体能力排名。完整对照表、冻结源码哈希与机器可读日志见 [`COMPARISON.md`](ash_bench/experiments/codesign_t2_round1/COMPARISON.md)、[`codesign_t2_round1/README.md`](ash_bench/experiments/codesign_t2_round1/README.md) 与 [`comparison.json`](ash_bench/experiments/codesign_t2_round1/comparison.json)。

## 快速开始

自动化工具链安装脚本面向具备 Bash、Git、`curl`、`tar` 与网络访问的 Linux x86-64 环境，会在 `ASH_WS` 内创建独立的 micromamba 环境并安装 Python 3.11、Clang/LLD、Verilator、Icarus Verilog、Yosys 及 PicoRV32 RTL 依赖（单独执行 `pip install -e ./ash_bench` 仅安装 Python 评测包，不包含编译器与 RTL 仿真工具）。

### 1. 安装工具链并运行基线功能检查

```bash
git clone https://github.com/0huu/ASH-Bench.git
cd ASH-Bench
export ASH_WS="$PWD/.ash-workspace"
ASH_INSTALL_PNR=0 bash ash_bench/scripts/bootstrap_remote.sh
export PATH="$ASH_WS/envs/micromamba/envs/ash_core/bin:$PATH"
python -m pip install -e ./ash_bench

# 对 M1 基线芯片执行 Gate 0 与 Gate 1 检查
python ash_bench/scripts/run_smoke.py --out "$ASH_WS/runs/smoke"

# 下载官方 Fashion-MNIST 数据集并运行 T2 + T3 功能测试
python ash_bench/scripts/prepare_fashion_mnist.py
python ash_bench/scripts/run_functional.py \
  --build "$ASH_WS/runs/smoke/gate1" \
  --out "$ASH_WS/runs/functional.json"
```

### 2. 复跑冻结的 T2 协同设计提交

```bash
export ASH_WS="$PWD/.ash-workspace"
export PATH="$ASH_WS/envs/micromamba/envs/ash_core/bin:$PATH"
python ash_bench/experiments/codesign_t2_round1/judge.py \
  --candidate ash_bench/experiments/codesign_t2_round1/frozen/sol \
  --out "$ASH_WS/runs/codesign-rerun/sol" \
  --seeds 239483610 1684472814 1192023513
```

将 `frozen/sol` 替换为 `frozen/luna`、`frozen/terra` 或 `frozen/baseline` 即可评测其余冻结提交。工具环境、下载数据集与运行产物均保存在 `.ash-workspace/` 目录中（已排除在 Git 之外）。单元测试与 `sky130` 物理预检查命令见 [`ash_bench/README.md`](ash_bench/README.md)。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`ash_bench/ash_bench/shell/`](ash_bench/ash_bench/shell) | 固定顶层 RTL 壳层（`ash_chip_top.v`）、C99 硬件抽象层（`ash_hal.h`）、SRAM 宏模型、链接脚本与 Verilator 仿真驱动 |
| [`ash_bench/ash_bench/gates/`](ash_bench/ash_bench/gates) | Gate 0 静态与四值检查、Gate 1 可编程与冷启动检查，以及 Gate 2/3 物理与缩放评测框架 |
| [`ash_bench/ash_bench/tasks/`](ash_bench/ash_bench/tasks) | 任务 episode 生成器、Fashion-MNIST 数据加载与变换、学习对照与评价函数 |
| [`ash_bench/ash_bench/baselines/m1_smoke_chip/`](ash_bench/ash_bench/baselines/m1_smoke_chip) | M1 参考协同设计基线（`plan_and_ref.py`、`kernel.c`、`chip_core.v`） |
| [`ash_bench/scripts/`](ash_bench/scripts) | 工具链初始化、数据准备、冒烟检查与评测入口脚本 |
| [`ash_bench/experiments/codesign_t2_round1/`](ash_bench/experiments/codesign_t2_round1/README.md) | T2 盲测实验协议、冻结提交（`sol`、`luna`、`terra`、`baseline`）、裁判脚本与结果汇总 |
| [`ash_bench/README.md`](ash_bench/README.md) | 环境验证、单元测试套件与物理签核边界说明 |
| [`benchmark_redesign.md`](benchmark_redesign.md) | ASH-Bench 完整架构设计与目标物理评测协议 |
