# 流水线策略与冲突

下表是 [`_pipeline_candidates`](../../third_party/ascend/backend/runtime/autotuner.py) 的实验分组规则。手写独立 Config 可绕过该过滤。编译器是否真正使用该策略还受目标架构、IR 匹配和回退影响。

| 目标策略 | DynamicCV | Preload | Workspace | 其他条件 |
|---|---|---|---|---|
| 基线 | 关 | 关 | 0 | 关闭后端 Workspace 流水的对照 |
| Unroll | 关 | 关 | 2/4 | 验证实际后端模式 |
| Preload / Skew | 关 | 开 | 2/4 | 验证实际后端模式 |
| DynamicCV | 开 | 关 | 0 | 仅 A5，搜索核内、跨核及 GM 槽位 |

## 展开规则

- 开启 DynamicCV 时，过滤显式 Preload、MixedCV 关闭、非零 Workspace 或结构化 GM 数量大于 1 的组合。补齐缺省 Preload=False 和 Workspace=0，移除 Lazy Loading 和手动同步注入开关。
- 显式关闭 DynamicCV 后移除三种槽位数及 Outer Main Loop。Workspace=0 时跳过 Preload，移除 Lazy Loading。只指定 Preload=True 时自动补 DynamicCV=False。A5 可能默认启用 DynamicCV，建议所有流水实验显式设置该轴。
- `ub-aware-op` 统一使用 Merge 0，其他两种 VF 模式各保留 3 级。关闭 AutoVectorize V2 后移除对应融合上限。全部冲突时展开器抛出异常。
- `multibuffer_mode` 与显式 `num_stages` 互斥。使用 `get_max_configs` 扩展结构化缓冲模式时，基准 Config 也要指定 `num_stages=None`。
- 预算策略中的 `vf_merge_level=0` 会覆盖各候选的 Merge 级别。联合搜索 VF 时省略该全局覆盖，将级别放进候选本身。

## 需要验证的编译器行为

检查 [compiler.py](../../third_party/ascend/backend/compiler.py) 的 `ttir_to_linalg`、`_adjust_metadata_by_module_result` 及 BiSheng 参数构造。DynamicCV 尝试时会改写 Workspace、MixedCV 和同步选项，回退时可能恢复。取证时保留请求值、最终 metadata、实际编译命令及重试结果。

`buf_slot_num_of_gm` 写入模块属性后的实际消费者仍需核实。`enable_cube_block_merge` 的主流水接线也未确认。`enable_buffer_insert_optimization` 属于后端管理项。不要把这些开关的名称直接解释为已经发生的 IR 变换。

参考讨论来自 2026 年 12 月的“分析流水线可配置参数与冲突”。上表已包含复现实验所需的条件。
