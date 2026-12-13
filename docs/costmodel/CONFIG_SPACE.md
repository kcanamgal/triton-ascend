# Config 搜索空间与复现实例

[配置展开实现](../../third_party/ascend/backend/runtime/autotuner.py) 中的 `get_autotune_cv_config`、`get_max_configs` 和 `_expand_configs_with_hints` 共用候选过滤逻辑。显式传入 CV 轴时，生成器跳过未指定的传统 TileMix、Workspace 等预设。需要比较的参数应显式给出。

## 各维度

| 类别 | 参数 | 取值说明 |
|---|---|---|
| Kernel | `BLOCK_M/N/K` 等 constexpr | 由算子提供，作为外层配置族 |
| 流水 | `enable_dynamic_cv_pipeline`, `enable_preload`, `enable_mixed_cv`, `enable_outer_main_loop`, `enable_lazy_loading`, `disable_auto_inject_block_sync` | 布尔值 |
| 交接深度 | `buf_slot_num_of_veccore`, `buf_slot_num_of_crosscore`, `buf_slot_num_of_gm` | 展开器接受正整数，后端有效范围需实测 |
| 缓冲 | `multibuffer`, `multibuffer_mode`, `set_workspace_multibuffer` | 开关、各级计数字典、Workspace 0/2/4 |
| VF | `vf_fusion_mode`, `vf_merge_level` | 下例三种模式，级别 0/1/2 |
| 融合与布局 | `enable_vf_stack_limit`, `hfusion_enable_multiple_consumer_fusion`, `enable_auto_vectorize_v2`, `enable_flatten`, `enable_ubuf_saving` | 布尔值 |
| 融合上限 | `auto_vectorize_v2_max_fused_ops_num`, `prevec_max_fused_ops_num` | 正整数 |
| TileMix | `tile_mix_cube_loop`, `tile_mix_vector_loop` | 2/4/8 |

## 复现 63 个候选

```python
from triton.backends.ascend.runtime.autotuner import get_autotune_cv_config

configs = get_autotune_cv_config(
    enable_dynamic_cv_pipeline=[False, True],
    enable_preload=[False, True],
    set_workspace_multibuffer=[0, 2, 4],
    buf_slot_num_of_veccore=[2, 3],
    buf_slot_num_of_crosscore=[1, 2],
    buf_slot_num_of_gm=[1],
    vf_fusion_mode=["max-parallel", "all-op", "ub-aware-op"],
    vf_merge_level=[0, 1, 2],
)
assert len(configs) == 63
```

432 个原始组合经[过滤与去重](PIPELINE_CONFLICTS.md)得到 5 个后端策略和 4 个 DynamicCV 深度对，每个搭配 7 个 VF 策略。此前讨论的 A–H 矩阵只取 3 个 DynamicCV 深度对，本例多了 `(2,2)`。这些计数描述 Python 候选，实际生成的不同二进制数量待核实。

## 复现 UB 模型的 12 个坐标

```python
ub_configs = get_autotune_cv_config(
    enable_dynamic_cv_pipeline=[True],
    buf_slot_num_of_veccore=[1, 2, 3],
    buf_slot_num_of_crosscore=[1],
    buf_slot_num_of_gm=[1],
    vf_merge_level=[0],
    multibuffer_mode=[dict(ub=m, gm=1, l1=1, l0c=1) for m in range(1, 5)],
)
assert len(ub_configs) == 12
```

前一组缺少 `(1,1)` 基线和显式 UB 模式，不能直接用来验证增量模型。每个 Tile 都应保留基线。测试见 [test_multibuffer_autotune.py](../../third_party/ascend/unittest/pytest_ut/test_multibuffer_autotune.py)。
