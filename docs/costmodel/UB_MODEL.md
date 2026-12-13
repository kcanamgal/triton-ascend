# A5 UB 容量模型

## 模型输入和校准

[UbCostModel](../../third_party/ascend/costmodel/ub/cost_model.py) 读取 DynamicCV 的 PlanComputeBlock 后 IR。`prepare` 完成结构分析，`evaluate_all` 复用结果评估 12 个坐标。独立 CLI 可用以下命令检查一个坐标。

```bash
python -m third_party.ascend.costmodel.ub --ir after-plan-compute-block.mlir \
  --intra-cache-num 3 --multibuffer-num 4 --benchmark-runs 0 --format json
```

离线无证书时只能得到相对增量。匹配的基线证书、无复用证据和容量条件都满足时才可给出安全判定。结构不支持或交互来源无法解释时返回未知。见 [evaluate.py](../../third_party/ascend/costmodel/ub/stages/evaluate.py)。

## 增量公式

- `d=buf_slot_num_of_veccore` 取 1、2、3。`m=multibuffer_mode["ub"]` 取 1、2、3、4。
- 当前 Profile 将 VECTOR 的第 0 维除以 2，按元素位宽计算物理字节并向上对齐 32 B。无法整除时不支持该投影。Profile 容量 253952 B，即 248 KiB，用户预算可更低。
- [DynamicCV 分析](../../third_party/ascend/costmodel/ub/stages/analyze_dynamic_cv.py) 追溯循环 SSA 与 yield，按依赖字节权重选择可移动的计算边界，汇总跨块 Vector 结果的单份大小 D。
- [普通缓冲分析](../../third_party/ascend/costmodel/ub/stages/analyze_buffer_families.py) 识别普通 Load/Store 等缓冲的单份大小 M。排除 Cube GM Load、固定预标记 GM Load 和 Fixpipe 类路径。打包 Load 的局部 SSA 按 Scope 归属。
- [参数化实现](../../third_party/ascend/costmodel/ub/stages/build_parametric_model.py) 使用有效计数 (1,2,3)，普通步长对所有 d 相同，交互表全零。

```text
ΔU(d,m) = (d−1) × D + (m−1) × M
预测峰值 = 编译器基线 U(1,1) + ΔU(d,m)
```

例如测试中的 `64×64×f16` 普通 Buffer 每份为 4096 B，m 从 1 增至 4 时增量为 12288 B。该样例 D 为零。真实地址复用可能改变线性关系。

## Runtime 适用范围

以 [ub_model_coordinates](../../third_party/ascend/backend/runtime/costmodel_runtime.py) 为准。A5 动态流水和 Multibuffer 开启，Preload 显式关闭，VF Merge=0，Fusion 缺省或 max-parallel，inter/load 均为 1，Workspace 缺省或 0，结构化模式其余三项 gm/l1/l0c 均为 1。

关闭 UB Saving、Outer Main Loop、VF Stack Limit，保留 AIV 子块绑定与默认缓冲限制。显式设置多消费者融合、融合上限、Lazy Loading、AutoVectorize V2 或 Flatten 会退出预测，即使布尔值为 False。这些保护条件限制预测适用性，候选仍可走实际编译。

## 预算和最终判定

1. 按 TTIR、运行时绑定和除两轴外的编译选项分组。每组需有 `(1,1)` 和至少另一个坐标。运行时不会自动补基线。
2. `_estimate_ub_groups` 编译基线，读取 BiSheng 峰值位数并向上转换为字节，结合捕获的 IR 增量预测同组候选。缺少基线或 IR 时保留未知状态。
3. `peak + margin ≤ budget` 优先，`peak − margin > budget` 靠后，其余及缺失值归入不确定组。名额大于 1 时尽量留一个验证位置。候选不足时可补入预测超预算者。
4. 每个实际编译候选均检查 BiSheng 报告。缺报告或超预算者不能实测。`top_k=1.0` 跳过预测裁剪，用于全量对照。整数 `1` 则表示一个名额。

[PlanLite](../../third_party/ascend/costmodel/ub/memory_planner.py) 已实现冲突检测、存活下界和若干放置顺序。当前投影标记 `projected_entry_graph_complete=False`。无复用总量超预算仍可能通过地址复用，不能作为硬淘汰依据。
