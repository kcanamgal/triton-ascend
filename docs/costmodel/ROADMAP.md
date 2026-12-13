# 后续开发与验证

## P0 先核对实际生效配置

先选一个 A5 混合核算子和固定输入。保留同一 Tile 下的 PlanComputeBlock IR、最终编译命令、版本、优化诊断、UB 报告和重试日志。可从 [fused attention 主机样例](../../third_party/ascend/unittest/costmodel_ut/smoke_fused_attention.py) 开始，构建要求见 [模型说明](../../third_party/ascend/costmodel/README.md)。

1. 跑 [12 个 UB 坐标](CONFIG_SPACE.md)，先核对基线与其余 11 个点。分别记录预测增量、实际峰值差和残差。验证同一 d 下 m 的步长，以及同一 m 下 d 的步长是否稳定。
2. 固定流水和缓冲深度，逐一切换 7 种 VF 策略。核对参数经过 Config、JIT 清理、编译命令到最终 IR 是否一致。重点排查全局 Merge 覆盖、DynamicCV 回退和编译器自动重试。按实际生效配置分组，记录哪些请求最终等价。
3. 比较 VF 前后必须物化的 Tensor、临时分配、对齐、别名和生命周期。先解释偏差来自 Buffer 消除、数量变化还是复用关系变化，再决定使用独立基线或新增公式。
4. 补全 MemoryEntry 图，比较无复用总量、最大同时存活量、PlanLite 放置峰值和 PlanMemory 结果。用最小 IR 回归覆盖跨迭代、Inplace 和地址冲突。没有完整图证据时继续保留未知及实编译校验。

## P1 扩展流水和缓冲

- 固定 Intra 深度，改变 Inter 和 Load。检查 GM 属性是否真正被 Pass 消费。分别计量 GM Workspace 与 Vector 本地接收缓冲，避免将 GM 字节重复计入 UB。
- 对照基线、Unroll、Preload，按需切换 Lazy Loading。后端流水需要新的 IR 采样点，先追踪展开后的加载位置、临时 Buffer 和重叠区间。
- 对照 UB Saving、TileMix、布局及融合上限。为每个新支持的 Profile 增加坐标校验、失败回退和最小回归，再放宽模型入口。

## P2 联合优化与验收

逐步加入 L1、L0C、Workspace 的独立资源预算和 TTIR 本地多缓冲性能收益。保留候选全量对照。验证规范见 [NPU 对照手册](../../third_party/ascend/costmodel/NPU_VALIDATION_HANDOFF.md)。

同一目标和预算下，隔离编译缓存，对比 `top_k=1.0` 与短名单。记录正确性、模型覆盖率、UB 误差及超预算误判、编译与实测数量、端到端调优耗时和 `regret = 选中耗时 / 最快合格耗时 − 1`。将基线编译和回退计入总耗时。当前没有设备测量数据，性能收益和可接受阈值待实验确定。
