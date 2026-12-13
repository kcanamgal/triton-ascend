# Ascend Cost Model 换机入口

2026-12-14 交接。当前开发分支为 `tmp_ub_costmodel`，起点为 `wyz/ub_cost` 的 `9ef052298`。新设备先确认已检出包含本次代码和文档的提交。

1. 阅读 [项目状态与复现步骤](PROJECT_CONTEXT.md)，核对子模块版本并运行主机测试。
2. 对照 [搜索空间](CONFIG_SPACE.md) 和 [参数冲突](PIPELINE_CONFLICTS.md) 理解候选如何生成。
3. 阅读 [TTIR 计时](TTIR_MODEL.md)、[UB 容量](UB_MODEL.md) 和 [后续实验](ROADMAP.md)。

## 新会话提示词

> 请用中文继续 A5 混合核 Cost Model 开发。先阅读 docs/costmodel/README.md 和链接文档，核对当前 Git、子模块和工具链版本。上一阶段已扩展 Config 搜索空间，UB 增量预测仅覆盖受限的 12 个状态。请从 ROADMAP 的 P0 开始，先核对请求配置和编译器实际生效配置，再分析 VF 融合及地址复用对 UB 峰值的影响。区分源码推断、主机测试与 NPU 实测。
