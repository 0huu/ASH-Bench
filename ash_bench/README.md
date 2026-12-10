# ASH-Bench implementation

[English overview](../README.md) | [中文概览](../README.zh-CN.md)

算法、C99 固件与 Verilog 芯片协同设计基准。目标协议见 [benchmark_redesign.md](../benchmark_redesign.md)，当前可复现的单题实验见 [T2 co-design](experiments/codesign_t2_round1/README.md)。

## 环境安装

初始化脚本面向 Linux x86-64，需要 Bash、Git、curl、tar 和网络访问。它通过 micromamba 安装 Python 3.11、Clang/LLD、Verilator、Icarus Verilog、Yosys 等工具，并安装 PicoRV32 依赖。在仓库根目录执行：

```bash
export ASH_WS="$PWD/.ash-workspace"
ASH_INSTALL_PNR=0 bash ash_bench/scripts/bootstrap_remote.sh
export PATH="$ASH_WS/envs/micromamba/envs/ash_core/bin:$PATH"
python -m pip install -e ./ash_bench
```

`ASH_WS` 必须在各条命令中保持一致；新开终端时需重新设置。工作目录包含工具环境、数据集、构建产物和运行记录，不纳入 Git。Python 包要求 Python >=3.10；`pip install` 本身不提供 EDA 工具链。macOS 和 Windows 不直接适用上述 Linux 初始化脚本。

## 功能验证

在仓库根目录、上述环境中运行：

```bash
python ash_bench/scripts/run_smoke.py --out "$ASH_WS/runs/smoke"
python ash_bench/scripts/prepare_fashion_mnist.py
python -m unittest discover -s ash_bench/tests -v
python ash_bench/scripts/verify_fashion_reference.py \
  --build "$ASH_WS/runs/smoke/gate1" \
  --out "$ASH_WS/runs/reference.json"
python ash_bench/scripts/run_functional.py \
  --build "$ASH_WS/runs/smoke/gate1" \
  --out "$ASH_WS/runs/functional.json"
```

`run_smoke.py` 执行 Gate 0/1：固件编译、RTL 静态规则、结构与四值检查，以及三种尺寸的可编程功能检查。基线检查比较多步训练权重、冷启动预测及单步整数参考结果。

`run_functional.py` 默认在真实 Fashion-MNIST T2 和程序生成的 T3 上运行 16/64/256 步训练、冷启动推理和学习对照。输出标记为 `functional_debug_not_scored`；固定 10 ns 仿真时钟不用于宣称实际芯片频率或正式面积、能耗分数。可使用 `--seed` 选择种子，使用 `--tasks t2_cluttered_vision` 仅运行视觉任务。

## 任务与持久状态

- **T2 视觉分类**：官方 Fashion-MNIST 独立训练与测试集的全部 10 类，经过 16×16 下采样、4-bit 量化、平移、噪声块与密钥变换。旧合成数据仅通过 `--t2-source synthetic` 显式启用。
- **T3 状态追踪**：程序生成任务，使用相同的训练与冷启动验证框架。
- **T1 序列任务**：当前分类基线不支持其序列与 logits 协议，正式入口只开放 T2/T3。

训练和推理使用全新的仿真实例，仅裁判管理的权重区域跨阶段持久化。无训练、冻结权重与破坏学习信号的对照用于检查训练贡献。数据下载清单记录校验和，数据划分与变换由回归测试覆盖。

## 物理门控与计分边界

完整 Gate 2/3 尚未验证完成。Gate 0/1 通过不代表物理签核通过。

如需安装物理工具，可在相同 `ASH_WS` 下执行：

```bash
ASH_INSTALL_PNR=1 bash ash_bench/scripts/bootstrap_remote.sh
bash ash_bench/scripts/fetch_sram_views.sh
python ash_bench/scripts/run_benchmark.py \
  --precheck --out "$ASH_WS/runs/precheck"
```

预检查只验证综合、布局和全局布线。当前固定上游 SRAM 型号只有 TT 库，其生成记录标记为分析时序模型；不能将 TT 复用为 SS/FF，也不能将标准单元综合存储器视为已验证的 OpenRAM 硬宏。

完整物理流程要求 SRAM SS/TT/FF、GDS、LEF、SPICE 和 RC 提取规则。缺失视图时，`run_benchmark.py` 会停止。此前详细布线诊断在时间上限内未完成，未产生有效 DRC/LVS、多角时序或 IR-drop 签核结论。

即使通过物理门控，正式评分仍需要经过验证的活动率功耗模型、SRAM 事件能量和临界预算采样。目前固定 SRAM 功耗估计禁止用于正式评分；未经验证时输出保持 `score: null`。待能耗模型完成后，还需显式传入经过校准的 `--base-silicon` 与 `--base-energy`。

[T2 单题结果](experiments/codesign_t2_round1/COMPARISON.md)是周期预算功能代理分，独立于尚未完成的正式物理评分。

## 代码导航

| 路径 | 内容 |
| --- | --- |
| `ash_bench/config.py` | 存储映射、DRAM 模型、资源上限和预算配置 |
| `ash_bench/shell/` | 固定 RTL 壳层、HAL、启动代码和仿真 harness |
| `ash_bench/baselines/` | M1 分类基线 |
| `ash_bench/tasks/` | 任务生成、数据处理与评价函数 |
| `ash_bench/gates/` | 功能、物理与预算检查 |
| `scripts/` | 环境初始化、数据准备和评测入口 |
| `tests/` | 数据、结构与签核保护的回归测试 |
| `experiments/` | 实验协议、冻结提交和结果汇总 |
