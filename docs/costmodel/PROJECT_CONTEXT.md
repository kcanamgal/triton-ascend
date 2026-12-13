# A5 Cost Model 工程交接

目标是在 UB 预算内减少 autotune 编译和实测次数，同时保留接近全量搜索最优值的配置。主入口见 [运行时](../../third_party/ascend/backend/runtime/costmodel_runtime.py) 和 [原模型使用说明](../../third_party/ascend/costmodel/README.md)。

## 换机复现

交接时本地分支 `tmp_ub_costmodel` 基于 `9ef052298`。该哈希只包含原有 UB/TTIR 集成。切换设备后检查最新提交是否包含 `_pipeline_candidates` 和新增测试。如果推送时使用了其他分支名，替换下面的分支参数。

```bash
git clone --branch tmp_ub_costmodel --recurse-submodules git@github.com:kcanamgal/triton-ascend.git
cd triton-ascend
git status -sb
git log -1 --oneline
git submodule status third_party/ascend/AscendNPU-IR
git grep -n _pipeline_candidates -- third_party/ascend/backend/runtime/autotuner.py
```

个人仓库为 `origin`。如需追踪上游，另加 `upstream` 指向 `triton-lang/triton-ascend`，`wyz` 指向 `wangyuzhong12/triton-ascend`。

| AscendNPU-IR 来源 | 提交 |
|---|---|
| 主仓库基点记录 | `4dae2d0b0a45fad8206dd27b35a6a1c62b27a9b5` |
| 原设备分析时实际检出 | `bb13ef6120526aa3df6f950006af5ec0e585d2f6` |
| UB [A5 profile](../../third_party/ascend/costmodel/ub/a5_profile.json) 记录 | `4b9f1a56092d66a991b857ca4ca2b40f2cf06e53` |

递归克隆会使用提交中记录的子模块版本。复现原设备分析时，先确认子模块工作区干净，再在子模块中 fetch 实际提交并 checkout。记录使用的版本。三者的编译兼容性和模型校准一致性仍需验证。

## 本轮改动与边界

- [配置展开](../../third_party/ascend/backend/runtime/autotuner.py) 增加 CV/VF 搜索轴、组合过滤和去重。原始无参 MixCV 预设为 8 个。
- [编译器](../../third_party/ascend/backend/compiler.py) 接入 Lazy Loading，[参数清理](../../third_party/ascend/backend/utils.py) 允许 VF Merge 传入。需验证目标工具链的参数支持和实际 Pass 行为。
- `ub_model_coordinates` 收紧适用条件。当前只扩展了搜索与兼容检查，VF、Preload 等成本公式仍待开发。
- 原有提交按依赖顺序为 `6dc1741a0` 模型移植、`c21d9a1e9` 打包 Load、`5d3d2a4d5` 对照工具、`76263889a` TTIR 剪枝、`73785a1ce` UB 预算。其他分支上的 SIMD/SIMT RouteModel 单独演进。

## 主机验证

在仓库根目录使用装有 pytest 的 Python。以下命令跳过设备相关 conftest，覆盖配置展开、UB 结构、运行时和对照工具。

```bash
python -m pytest -q --noconftest \
  third_party/ascend/unittest/pytest_ut/test_multibuffer_autotune.py \
  third_party/ascend/unittest/costmodel_ut/test_costmodel_runtime.py \
  third_party/ascend/unittest/costmodel_ut/test_ub_model.py \
  third_party/ascend/unittest/costmodel_ut/test_npu_compare.py
```

原设备结果为 91 项通过。两条警告来自未注册的 backend 标记和模拟评分异常。配置测试通过 AST 提取部分定义，覆盖范围不含完整 JIT 和设备编译链。源码构建见 [安装指南](../en/installation_guide.md)。原设备缺少 `bishengir-compile`，尚无新增选项的 NPU 性能或 UB 精度数据。
