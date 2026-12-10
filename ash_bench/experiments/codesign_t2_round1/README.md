# Luna / Terra / Sol：T2 co-design 单题试验

本轮已完成，排名为 sol（53.07）> luna（38.48）> terra（34.49）；原始 baseline 为 17.94。详见 [最终对比](COMPARISON.md) 和 [结构化结果](comparison.json)。四份实现均通过门控，72 组终测运行全部成功；分数、源码哈希及学习对照已独立核验。原始日志和固件位于工作区 `runs/codesign-t2-round1/results/`，其中 `audit.json` 记录复核结果。

本轮从同一份 M1 baseline 独立出发，各自提交算法、C99 固件、可综合 RTL 和纯预算规划函数。模型版本为 `gpt-6-luna`、`gpt-6.1-terra`、`gpt-6.2-sol`。每位最多两轮公开 seed 1001 的开发反馈；基础设施故障不计轮次。最终修复可在最后一轮反馈后提交，但不再获得额外公开或终测反馈。

- `TASK.md`：在模型开始开发前确定的同一题面与计分规则。
- `protocol.json`：预算、模型版本、推理上限等参数。
- `freeze.json`：提交冻结时的源码哈希与随后随机选择的三个终测种子。
- `frozen/`：最终被评测的文件；评测后不修改。
- `judge.py` / `test_judge.py`：统一裁判与分数公式测试。
- `summarize.py`：将原始结果生成比较表。
- `immutable-source-manifest.json`：与前轮 benchmark 快照核对一致的公共代码。

这是周期预算的功能代理分，不是完整 ASH-Bench 物理总分。没有通过候选硬件的面积、时序、DRC/LVS 或片上能耗签核，固定 10 ns 只用于统一模拟外存时序。结果仅适用于这一题和这一轮，不构成模型总体能力排名。

按[项目首页](../../../README.zh-CN.md)配置工具链后，从仓库根目录复跑单份最终提交（下列种子来自 `freeze.json`）：

```bash
export ASH_WS="$PWD/.ash-workspace"
export PATH="$ASH_WS/envs/micromamba/envs/ash_core/bin:$PATH"
cd ash_bench
python scripts/prepare_fashion_mnist.py
python experiments/codesign_t2_round1/judge.py \
  --candidate experiments/codesign_t2_round1/frozen/luna \
  --out "$ASH_WS/runs/codesign-rerun/luna" \
  --seeds 239483610 1684472814 1192023513
```

输出包括完整门控日志、固件、每个种子/预算/控制的准确率与周期，以及源码 SHA-256。每次训练和推理均使用全新的仿真实例，仅权重区跨阶段持久化。
