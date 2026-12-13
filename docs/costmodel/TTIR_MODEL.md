# TTIR 性能模型

## 从 Config 到耗时

[Runtime](../../third_party/ascend/backend/runtime/costmodel_runtime.py) 的 `_materialize_costmodel_input` 复用 JIT binder 和优化后的 TTIR 阶段，绑定标量及需要的 grid 维度，使用 PID 0 作为代表。`costmodel_bench` 通过 [C++ 入口](../../third_party/ascend/triton_ascend.cc) 在进程内执行模型，构建需开启 `TRITON_ASCEND_ENABLE_COSTMODEL_INPROC=ON`。

1. 内联和符号清理后，`ConvertTritonToAscend` 将 dot、load、store、向量运算映射到模型 IR。`InsertDataTransfers` 补充跨存储空间的传输。
2. `AssignOpIDs` 编号，`EstimateCycles` 调用操作接口，记录单次周期和硬件单元。
3. [PipelineAnalysisPass](../../third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp) 推导循环次数、建立 SSA 依赖、计算资源工作量并应用调度修正。无法解析循环次数时可能评分失败。
4. 桥接层读取 `ascend.scheduled_cycles`，按 `cycles / (GHz × 1000)` 转为微秒。最终 Config 由 benchmark 决定。

## 单操作和基础资源模型

[算子公式](../../third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp) 查询 [硬件参数](../../third_party/ascend/costmodel/lib/AscendModel/Analysis/HardwareConfig.cpp)。

| 操作 | 计算方法 |
|---|---|
| Matmul | 按 L0 限制选择 K0，依次尝试 256、128、64，回退 32。首块搬运时间加上剩余 L1→L0 搬运与计算时间的较大值，再加启动成本。计算 repeat 按 M/K/N 基本块分别向上取整后相乘 |
| Vector | 常用指令按 `ceil(bytes/256) × 指令周期 + 启动周期`，部分操作使用固定系数 |
| Reduce | `W=2048/bits`, `V=ceil(N/W)`，估算 `V + floor(log2 W) + floor(log2 V) + 启动周期` |
| 搬运 | 按源、目标、核数和包大小查带宽，字节数除带宽后转换为周期 |

[调度器](../../third_party/ascend/costmodel/lib/AscendModel/Analysis/PipelineAnalysis.cpp) 取硬件空闲时间和前驱完成时间的最大值作为节点开始时间。单次 DAG 完成周期保存在 `ascend.scheduled_cycles_one_iter`。最终基础值来自下列资源汇总。

```text
work[u] = sum(duration × loop_multiplier)
cube = max(Cube, CubeMTE2, FixPipe)
transfer = VecMTE2 + MTE3（互斥时），否则取两者最大值
vector = max(Vector, transfer)
base = max(cube, vector)
```

## 三类调度修正

- **TileMix** 按分段前后超出 L0C 或 UB 容量的字节比例估算搬运压力差，重新求瓶颈路径，再加同步和新增分段控制成本。
- **Workspace Multibuffer** 按有限 FIFO 模拟跨核交接。槽位深度 B 下，生产者 i 等待消费者 i−B 释放槽位。增加同步和超过基础时间的队列等待。普通本地 UB 多缓冲的耗时收益仍缺生命周期证据。
- **DynamicCV** 设置 `ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL=1` 才启用分段调度。Off 图加入迭代屏障，On 图按 intra/inter/load 深度添加槽位复用边。参考项为 `off − base`，有效优化项为 `on + 同步 + 控制 − off`。有效 DynamicCV 与普通 Workspace 增量互斥。

总周期汇总基础值、TileMix、Workspace、DynamicCV 参考和优化项。排查时先看 `ascend.cv_feature_mode` 和各优化的跳过原因。不同 VF 策略、普通 UB 副本数可能得到相同评分。完整 grid 尾核、最终融合与实际地址复用仍需通过设备对照评估。
