# 分析这个项目10天内与cost model相关建模的提交，告诉我它们都做了什么

> 分析这个项目10天内与cost model相关建模的提交，告诉我它们都做了什么

<details><summary>1 previous message</summary>

> 我会检查当前分支及本地已有远端分支近 10 天的提交，逐个核对与 cost model 建模有关的代码变更。
</details>

当前检出的 `wyz/ub_cost`（`HEAD` 为 `9ef052298`）把 **TTIR 耗时预测和 UB 容量预算接入了 Ascend autotune**。本地可见的其他分支还更新了 SIMD/SIMT 访存与调度计价，以及 BlockAuto 的合并评分。这些改动目前分布在不同分支上。

我按北京时间 **12 月 2 日 00:00 至 12 月 12 日 00:00** 的提交时间检查了本地 Git 引用，未刷新远端。同一 PR 在不同分支上的重放合并说明。

## 当前 HEAD：TTIR 调度、UB 建模和 autotune

| 提交 | 做了什么 |
|---|---|
| 12-02 `6dc1741a0` | 移植两套模型。**TTIR 模型**估算候选 kernel 的主体执行时间，把 TileMix、workspace 多缓冲和 DynamicCV 调度纳入分析，支持按 DynamicCV segment DAG 调度。**UB 模型**从 PlanComputeBlock IR 提取缓冲区族及分配关系，预测 A5 DynamicCV kernel 改变缓冲槽数和 UB 多缓冲数后的峰值增量。 |
| 12-02 `c21d9a1e9` | 修正 UB 模型对编译器打包的 GM load 的识别和归账，使这类 load 对应的缓冲占用进入模型，并增加回归测试。 |
| 12-04 `5d3d2a4d5` | 增加 NPU 对照工具 `npu_compare`、测试及验证说明。它用于在同一 UB 预算下比较裁剪搜索与全量搜索，记录选中配置相对最快合格配置的性能差距、编译和实测候选数，以及端到端调优时间。 |
| 12-07 `76263889a` | 将 TTIR 评分接入 `@triton.autotune` 的可选 `costmodel` 策略。缓存未命中时，用实际标量参数和 grid 构建候选 TTIR，按预测耗时选 `top_k` 做实测。评分失败的候选仍可参与搜索，首批候选无可用结果时会回退，最终由实测决定。 |
| 12-08 `73785a1ce` | 在上述流程中加入 `ub_budget_bytes`。对符合条件的 A5 DynamicCV 候选，按配置族编译一个 `(1,1)` 基线，用编译器报告的 UB 峰值加上模型预测增量做预排序。任何进入实测的候选，包括回退候选，都必须有 BiSheng 的 UB 峰值报告且在预算内。`top_k=1.0` 可作为同预算全量搜索对照。 |
| 12-08 `95b8bf377` | 修复 pre-commit 检查，主要整理 C++、Python 和 JSON 格式及静态检查问题。 |

合并链上，`8c30bdba2` 首次纳入 UB/TTIR 工作，`4edf34283` 只删了一行空行，`9ef052298` 将带 UB 预算的版本合入当前 HEAD。`806c72d17` 在 `wyz/revert-1-ub_ljz_1202` 上回滚了首次接入，当前 HEAD 仍包含这套模型。

实现入口见 [costmodel README](./third_party/ascend/costmodel/README.md) 和 [autotune 运行时](./third_party/ascend/backend/runtime/costmodel_runtime.py)。

## SIMD/SIMT 分支：修正候选执行代价

这四个提交位于 `upstream/feature/simd-simt-compile-mode`。

| 提交 | 做了什么 |
|---|---|
| 12-05 `56742fcad` · #3389 | 修正 cumsum 等 PrefixScan 的两处计价。按**单个 program 的协作 warp 数**选校准参数，补入 1-warp 数据。拟合出的完成耗时每个 SuperBlock 组只计一次，其余资源成本仍随合并因子增长，避免高估多 program 的 SIMT 候选。 |
| 12-07 `582508398` · #3706 | 按逻辑 grid 和 AutoBlockify 调度分别计算满组、尾组的活跃 program 数，并用于 reduction、gather、scan 和标量读等待计价。连续尾部传输使用活跃 warp 对应的速率。同时识别同迭代 `load → SIMD scan → store`，消除主体访存重复计费，保留 setup 和交接开销。 |
| 12-08 `c3be7f501` · #3603 | 识别互补的奇偶 stride-2 store 对。后端会将它们改写为 UB 内 `VINTERLEAVE` 加一次连续写，新模型按这条实际路径计价，两条 store 各分摊一半。 |
| 12-08 `de3051576` · #3684 | 用统一的 W-factored 模型替换纯 Vector kernel 的连续 load/store 旧计价。新增 Ascend 950PR 校准配置，将连续访存纳入 SIMD/SIMT 路线比较，并区分读写流量、访存形状和并发下的带宽行为。 |

## BlockAuto：修正合并评分和决策

| 提交 | 做了什么 |
|---|---|
| 12-02 `8d249a13d` · #3564 | 在 CV 合并评分里识别内层单位步长的 block pointer，将其按连续访存计价，修正独立 dot program 的估算。 |
| 12-03 `cdcf36602` / `28e6eef9a` · #3629 | 从 TTIR 的 `scf.for` 迭代参数、`yield` 和 SSA 依赖构建跨迭代约束。评分据此区分必须串行等待的路径和可按吞吐重叠的操作，修正 CV 循环的预测时间。这两个哈希对应同一 PR。 |
| 12-08 `dd84ef51f` · #3750 | 有 `factor=1` 基线时，合并候选必须预测成本至少低 **5%** 才能进入排序，避免模型只预测到微小收益时触发合并。 |

以上结论来自提交差异和仓库文档，本次未运行 NPU 实测。当前 HEAD 上的模型可以影响哪些配置先被测，以及哪些配置满足 UB 预算，最终赢家仍由合格候选的实测时间决定。

> Generate a file named AGENTS.md that serves as a contributor guide for this repository.
> Your goal is to produce a clear, concise, and well-structured document with descriptive headings and actionable explanations for each section.
> Follow the outline below, but adapt as needed — add sections if relevant, and omit those that do not apply to this project.
>
> Document Requirements
>
> - Title the document "Repository Guidelines".
> - Use Markdown headings (#, ##, etc.) for structure.
> - Keep the document concise. 200-400 words is optimal.
> - Keep explanations short, direct, and specific to this repository.
> - Provide examples where helpful (commands, directory paths, naming patterns).
> - Maintain a professional, instructional tone.
>
> Recommended Sections
>
> Project Structure & Module Organization
>
> - Outline the project structure, including where the source code, tests, and assets are located.
>
> Build, Test, and Development Commands
>
> - List key commands for building, testing, and running locally (e.g., npm test, make build).
> - Briefly explain what each command does.
>
> Coding Style & Naming Conventions
>
> - Specify indentation rules, language-specific style preferences, and naming patterns.
> - Include any formatting or linting tools used.
>
> Testing Guidelines
>
> - Identify testing frameworks and coverage requirements.
> - State test naming conventions and how to run tests.
>
> Commit & Pull Request Guidelines
>
> - Summarize commit message conventions found in the project’s Git history.
> - Outline pull request requirements (descriptions, linked issues, screenshots, etc.).
>
> (Optional) Add other sections if relevant, such as Security & Configuration Tips, Architecture Overview, or Agent-Specific Instructions.

<details><summary>1 previous message</summary>

> I’ll check the repository’s build instructions, test layout, and recent commits before writing the contributor guide.
</details>

Created [AGENTS.md](./AGENTS.md), a 317-word contributor guide covering the repository layout, build and test commands, coding conventions, regression tests, and pull request requirements. I checked the referenced paths and build targets against the repository. No builds or tests were run for this documentation-only change.

> 分析这些TTIR模型的建模代码，梳理这个建模的模块架构和具体建模方法

<details><summary>4 previous messages</summary>

> 我会用 oil-explore 梳理当前 HEAD 的 TTIR 调用链，重点核对算子耗时、流水调度和 autotune 排序的计算方式。
>
> <details><summary>Explored 3 searches, a list, ran 2 commands</summary>
>
> <details><summary>Explored a file</summary>
>
> - Read `~/.codex/skills/oil-explore/SKILL.md`
>
> </details>
>
> - Ran `git log -1 --oneline`
>
> <details><summary>Explored 3 searches, a list</summary>
>
> - Listed files in `lib`
> - Searched for `def |run_costmodel` in `costmodel_runtime.py`
> - Searched for `addPass|create[A-Z]` in `PassRegistration.cpp`
> - Searched for `^(static |  void run|class |struct |double )` in `PipelineAnalysisPass.cpp`
>
> </details>
>
> - Ran `python3 /Users/li/.codex/skills/oil-explore/scripts/preferences.py get oil-explore --host codex`
>
> </details>
>
> <details><summary>Explored 2 files, 13 searches, ran 3 commands</summary>
>
> <details><summary>Explored 5 files, 6 searches</summary>
>
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
> - Searched for `latency|Latency|[wW]ave|[cC]ores|[cC]ycles` in `PerfReportPass.cpp`
> - Searched for `::[a-zA-Z]+\(` in `PipelineAnalysis.cpp`
> - Searched for `Analysis::|Analyzer::|Simulator::`
> - Searched for `^(\w+ |[a-zA-Z]+<).*\(` in `PipelineAnalysisPass.cpp`
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
> - Searched for `stats\.|Cycles|return|if \(`
> - Searched for `cycles|[lL]atency|1850|[fF]req` in `triton_ascend.cc`
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
>
> </details>
>
> - Ran `sed -n '452,500p;783,793p;1090,1100p;1240,1286p' third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
>
> <details><summary>Explored 2 files, 5 searches</summary>
>
> - Read `./third_party/ascend/backend/runtime/costmodel_runtime.py`
> - Searched for `run_costmodel|addPass|PassPipeline|parsePass` in `triton_ascend.cc`
> - Searched for `getHWUnit|::schedule|Mutex|earliest` in `PipelineAnalysis.cpp`
> - Searched for `estimated_cycles|Cycles\(` in `EstimateCycles.cpp`
> - Read `./third_party/ascend/backend/runtime/costmodel_runtime.py`
> - Searched for `estimateCycles|return .*ycles|bandwidth|throughput` in `AscendModelOps.cpp`
> - Searched for `tt.dot|Cube|Vector|Reduce` in `ConvertTritonToAscend.cpp`
>
> </details>
>
> - Ran `rg -n 'scheduled_cycles"|setAttr\("ascend.roofline' third_party/ascend/costmodel/lib/AscendModel/Transforms/*.cpp`
>
> - Ran `sed -n '157,217p;310,324p;424,445p' third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp`
>
> <details><summary>Explored a file, 2 searches</summary>
>
> - Searched for `estimateTransferCycles` in `HardwareConfig.cpp`
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
> - Searched for `runOnOperation|TODO|return;` in `InsertDataTransfers.cpp`
>
> </details>
>
> </details>
>
> <details><summary>Explored 2 files, 2 searches</summary>
>
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp`
> - Read `./third_party/ascend/costmodel/lib/AscendModel/Transforms/InsertDataTransfers.cpp`
> - Searched for `int64_t estimateVectorFromTable` in `AscendModelOps.cpp`
> - Searched for `cache|extra_args` in `costmodel_runtime.py`
>
> </details>
</details>

# Triton-Ascend TTIR Cost Model 建模架构分析

基于当前 `wyz/ub_cost` 分支（`9ef052298`）的代码分析，这套 TTIR Cost Model 是一套**基于编译器 IR、硬件参数、解析公式和流水线调度的白盒性能预测模型**。

它的主要目标是在算子完成编译、上板实测之前，预测不同编译配置下的 kernel 执行时间，为 autotune 提供候选配置排序和剪枝依据。

整个模型可以概括为：

> TTIR 语义提取 → 硬件操作映射 → 单算子周期估算 → 硬件流水线建模 → 编译优化收益建模 → 输出预测耗时

---

# 一、整体模块架构

## 1.1 架构图

```mermaid
flowchart TD
    A[Triton Kernel + Config] --> B[Autotuner]
    B --> C[生成优化后的 TTIR]
    C --> D[CostModel Runtime]
    P[运行时参数及编译选项] --> D
    D --> E[C++ MLIR Pass Pipeline]

    subgraph IR层[第一层 IR 抽象]
        E --> F[ConvertTritonToAscend]
        F --> G[InsertDataTransfers]
        G --> H[AssignOpIDs]
    end

    subgraph 算子层[第二层 单算子建模]
        H --> I[EstimateCycles]
        I --> I1[Cube 模型]
        I --> I2[Vector 模型]
        I --> I3[数据搬运模型]
    end

    subgraph 调度层[第三层 流水线建模]
        I1 & I2 & I3 --> J[PipelineScheduler]
        J --> K[基础 Roofline]
        K --> L1[TileMix]
        K --> L2[Workspace Multibuffer]
        K --> L3[DynamicCV Segment DAG]
    end

    HW[HardwareConfig 硬件参数] --> I
    HW --> J
    HW --> K

    L1 & L2 & L3 --> M[最终预测 Cycles]
    M --> N[预测 Latency us]
    N --> O[候选配置排序]
    UB[UB 容量模型] --> O
    O --> Q[Top-K 上板实测]
    Q --> R[最优 Config]
```

从架构上可以拆成五个模块。

| 模块 | 核心职责 | 输出 |
|---|---|---|
| Runtime | 生成 TTIR、获取编译配置、绑定参数 | 模型输入 |
| IR Modeling | 将 Triton 操作映射为 Ascend 硬件操作 | AscendModel IR |
| Operator Modeling | 计算每个操作的执行成本 | 单次执行 cycles |
| Pipeline Modeling | 分析依赖、资源竞争、流水并行及编译优化 | Kernel cycles |
| Autotune | 排序、剪枝、UB 约束、实测 | 最优配置 |

另有一个贯穿各层的 `HardwareConfig` 硬件参数模块。

## 1.2 代码目录

核心代码集中在 `third_party/ascend/costmodel/`。

```text
third_party/ascend/
├── backend/
│   ├── compiler.py
│   └── runtime/
│       ├── autotuner.py
│       └── costmodel_runtime.py       # Python 建模入口
│
├── triton_ascend.cc                  # Python/C++ 接口
│
├── costmodel/
│   ├── configs/                      # 硬件参数
│   ├── include/AscendModel/
│   │   ├── IR/                       # 模型 IR 定义
│   │   ├── Analysis/                 # 分析数据结构
│   │   └── Transforms/               # Pass 定义
│   │
│   ├── lib/AscendModel/
│   │   ├── IR/
│   │   │   └── AscendModelOps.cpp    # 单算子建模公式
│   │   ├── Analysis/
│   │   │   ├── HardwareConfig.cpp     # 硬件参数加载
│   │   │   ├── PipelineAnalysis.cpp  # 流水线调度器
│   │   │   ├── RooflineAnalysis.cpp
│   │   │   └── HIVMAnalysis.cpp
│   │   └── Transforms/
│   │       ├── ConvertTritonToAscend.cpp
│   │       ├── InsertDataTransfers.cpp
│   │       ├── AssignOpIDs.cpp
│   │       ├── EstimateCycles.cpp
│   │       ├── PipelineAnalysisPass.cpp
│   │       └── PerfReportPass.cpp
│   │
│   └── ub/                           # 独立的 UB 容量模型
│
└── unittest/costmodel_ut/            # 模型测试
```

其中最值得重点阅读的是以下四个文件。

| 文件 | 作用 |
|---|---|
| [AscendModelOps.cpp](./third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp) | 定义具体算子的数学建模公式 |
| [HardwareConfig.cpp](./third_party/ascend/costmodel/lib/AscendModel/Analysis/HardwareConfig.cpp) | 提供硬件带宽、吞吐量、延迟参数 |
| [PipelineAnalysis.cpp](./third_party/ascend/costmodel/lib/AscendModel/Analysis/PipelineAnalysis.cpp) | 实现硬件流水线调度 |
| [PipelineAnalysisPass.cpp](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp) | 汇总执行时间，实现三种编译优化建模 |

**最近这批 TTIR 建模提交的主要创新集中在 `PipelineAnalysisPass.cpp`，尤其是 TileMix、Workspace Multibuffer 和 DynamicCV 三部分。**

---

# 二、模型输入与执行流程

## 2.1 模型需要哪些输入

Python 入口位于 [costmodel_runtime.py:172](./third_party/ascend/backend/runtime/costmodel_runtime.py:172)。

使用方式如下。

```python
config, latency_us = costmodel_bench({
    "config": "workspace_2",
    "ttir": ttir,
    "arg_bindings": "pid_x=0",
    "hardware_config": "ascend_910b.json",
    "compile_params":
        "set_workspace_multibuffer=2,multibuffer=true",
})
```

| 输入 | 含义 | 用途 |
|---|---|---|
| `ttir` | 优化后的 Triton IR | 提取计算、访存、依赖关系 |
| `arg_bindings` | 运行时参数绑定 | 推导动态循环次数 |
| `hardware_config` | 硬件描述文件 | 查询硬件执行参数 |
| `compile_params` | 编译优化选项 | 预测不同调度策略的影响 |
| `config` | 当前候选配置 | 关联 autotune 候选 |

在 autotune 场景下，`_materialize_costmodel_input()` 会复用 JIT 编译器的参数绑定和 TTIR 生成流程。

```python
module = source.make_ir(...)

backend.add_stages(stages, options, source.language)

module = stages["ttir"](
    module,
    {**vars(options), "target": target},
)

ttir = str(module)
```

这意味着不同的 `BLOCK_M`、`BLOCK_N`、`BLOCK_K` 等 constexpr 参数，能够通过实际生成的 TTIR 反映到模型中。

代码位置：[costmodel_runtime.py:289](./third_party/ascend/backend/runtime/costmodel_runtime.py:289)。

## 2.2 C++ 建模执行过程

通过 `run_costmodel_inproc` 接口进入 MLIR Pass Pipeline。

代码位置：[triton_ascend.cc:623](./third_party/ascend/triton_ascend.cc:623)。

```cpp
pm.addPass(mlir::createInlinerPass());
pm.addPass(mlir::createSymbolDCEPass());

pm.addPass(createConvertTritonToAscendPass());
pm.addPass(createInsertDataTransfersPass());
pm.addPass(createAssignOpIDsPass());
pm.addPass(createEstimateCyclesPass(estimateOpts));
pm.addPass(createPipelineAnalysisPass(pipelineOpts));
```

整个过程运行在编译器进程内，TTIR 性能评分本身可以在生成设备二进制之前完成。

---

# 三、第一层建模：TTIR 到 Ascend 硬件操作

## 3.1 为什么需要一套独立的 AscendModel IR

TTIR 表达的是算子计算语义，而性能预测需要知道具体使用了哪些硬件资源。

例如：

```python
a = tl.load(A)
b = tl.load(B)
c = tl.dot(a, b)
d = tl.exp(c)
tl.store(D, d)
```

这个 Triton 程序在硬件层面涉及：

- GM 到 L1 的搬运。
- Cube 矩阵计算。
- Cube 向 Vector 的数据交接。
- Vector 指数计算。
- UB 到 GM 的写回。

模型通过一个独立的 MLIR Dialect 将这些操作显式表达出来。

## 3.2 操作映射关系

代码位置：[ConvertTritonToAscend.cpp](./third_party/ascend/costmodel/lib/AscendModel/Transforms/ConvertTritonToAscend.cpp:146)。

| TTIR 操作 | AscendModel 操作 | 硬件资源 |
|---|---|---|
| `tt.dot` | MatmulOp | Cube |
| `tt.load`，供矩阵计算使用 | CubeLoadOp | CubeMTE2 |
| `tt.load`，供向量计算使用 | VectorLoadOp | VecMTE2 |
| Cube 结果写出 | CubeStoreOp | FixPipe |
| `tt.store` | VectorStoreOp | MTE3 |
| `arith.addf` 等 | AddOp 等 | Vector |
| `math.exp` | 向量指数操作 | Vector |
| `tt.reduce` | Reduce 类操作 | Vector |
| `tt.broadcast` | BroadcastOp | Vector |

其中一个关键点是，模型会根据 load 的消费者区分 Cube Load 和 Vector Load。

因为两者使用的存储路径和硬件流水线不同。

## 3.3 显式建模跨核数据搬运

以矩阵计算后接 Vector 计算为例。

```mermaid
flowchart LR
    A[GM] -->|CubeMTE2| B[L1]
    B -->|MTE1| C[L0A / L0B]
    C -->|Cube| D[L0C]
    D -->|FixPipe| E[GM Workspace]
    E -->|VecMTE2| F[UB]
    F -->|Vector| G[UB]
    G -->|MTE3| H[GM]
```

转换过程中会将 Cube→Vector 的数据传递建模为：

```text
MatmulOp
    ↓
CubeStoreOp
    ↓
VectorLoadOp
    ↓
VectorOp
```

Vector→Cube 的方向也会补充相应的 store 和 load。

[InsertDataTransfers.cpp:91](./third_party/ascend/costmodel/lib/AscendModel/Transforms/InsertDataTransfers.cpp:91) 负责进一步补充搬运，并通过映射表避免部分重复搬运。

这些显式搬运操作同时为后续 Workspace 和 DynamicCV 模型提供跨核生产者与消费者关系。

需要注意，这里描述的是模型采用的硬件路径抽象，实际编译器在后续 lowering 中仍可能改变数据传递方式。

---

# 四、第二层建模：单算子执行周期

这部分是整个 Cost Model 的计算基础。

核心代码位于 [AscendModelOps.cpp](./third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp)。

每个支持建模的操作通过接口提供以下信息。

```cpp
estimateCycles(config)
getHWUnit()
getFlops()
```

`EstimateCyclesPass` 调用这些接口，在 IR 上记录 `estimated_cycles` 等属性。

## 4.1 Cube 矩阵计算模型

代码位置：[MatmulOp::estimateCycles:157](./third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp:157)。

Cube 使用的是一个包含分块、搬运与计算重叠、首块预热的解析模型。

假设计算：

\[
C_{M\times N}=A_{M\times K}B_{K\times N}
\]

### 第一步：根据 L0 容量选择 K0

从以下候选中选择能够容纳的最大分块。

\[
K_0\in\{256,128,64,32\}
\]

判断条件为：

\[
M K_0 \times 2 \leq L0_{limit}
\]

\[
N K_0 \times 2 \leq L0_{limit}
\]

这里容量判断固定使用 2 字节因子。实际计算搬运量时才使用输入数据类型的字节宽度。

### 第二步：估算 L1 到 L0 的搬运时间

设每个元素的字节数为 \(s\)。

\[
T_{copy}=
\frac{MKs}{BW_{L1\rightarrow L0A}}
+
\frac{NKs}{BW_{L1\rightarrow L0B}}
\]

带宽由硬件配置查询得到，查询时还考虑 K0 分块后的数据包大小。

### 第三步：估算 Cube 计算时间

设硬件基础计算块为：

\[
(M_b,K_b,N_b)
\]

所需硬件 repeat 次数为：

\[
R=
\left\lceil\frac{M}{M_b}\right\rceil
\left\lceil\frac{K}{K_b}\right\rceil
\left\lceil\frac{N}{N_b}\right\rceil
\]

计算周期：

\[
C_{compute}=R \times C_{repeat}
\]

其中 `C_repeat` 根据数据类型从硬件配置中读取。

### 第四步：考虑首块预热和计算搬运重叠

\[
T_{first}=
\frac{MK_0s}{BW_A}
+
\frac{NK_0s}{BW_B}
\]

最终采用：

\[
\boxed{
T_{cube}=T_{first}+
\max(T_{copy}-T_{first},T_{compute})
}
\]

转换成 cycles 后，再增加 Cube 启动延迟。

对应源码：

```cpp
double latency =
    std::max(copyTime - firstTile, computeTime)
    + firstTile;

return cycles + config.getCubeStartupLatency();
```

这个公式模拟了以下流水过程。

```text
时间 -------------------------------------->

MTE1   [Copy0][Copy1][Copy2][Copy3]
Cube          [Compute0][Compute1][Compute2]...

       |预热期|<-------流水重叠阶段-------->
```

因此，矩阵形状、数据类型、K 分块、搬运带宽、硬件计算吞吐量都会影响最终的预测结果。

---

## 4.2 Vector 向量计算模型

Vector 的大部分基础操作采用**指令周期查表模型**。

代码位置：[AscendModelOps.cpp:314](./third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp:314)。

模型假设每个 repeat 可以处理 256 字节数据。

设：

- \(N\) 为元素数量。
- \(s\) 为元素字节数。
- \(C_{inst}\) 为对应指令和数据类型的单次计算周期。

则：

\[
R=\left\lceil\frac{Ns}{256}\right\rceil
\]

\[
\boxed{
C_{vector}=R\times C_{inst}+C_{startup}
}
\]

对应源码：

```cpp
int64_t repeats = (n * elemBytes + 255) / 256;

VecCycleEntry e =
    config.lookupVecCycle(intrinsic, bits);

int64_t compute = e.compute * repeats;

return compute + config.getVectorStartupLatency();
```

例如对于 4096 个 FP16 元素进行加法：

```text
数据量  = 4096 × 2 = 8192 Bytes
Repeat = 8192 / 256 = 32

Cycles = 32 × VADD_FP16_Cycles + Startup
```

不同操作对应不同的指令参数，例如 VADD、VMUL、VSUB。

部分一元操作仍使用固定周期系数，因此不同算子的模型精细程度存在差异。

---

## 4.3 Reduce 归约模型

代码位置：[AscendModelOps.cpp:425](./third_party/ascend/costmodel/lib/AscendModel/IR/AscendModelOps.cpp:425)。

Reduce 使用树形归约的近似模型。

设向量宽度为：

\[
W=\frac{2048}{dtypeBits}
\]

向量数量为：

\[
V=\left\lceil\frac{N}{W}\right\rceil
\]

总耗时由遍历向量、向量内部归约、跨向量归约和启动延迟组成。

\[
\boxed{
C_{reduce}
=
V+\lfloor\log_2W\rfloor+
\lfloor\log_2V\rfloor+C_{startup}
}
\]

例如对 4096 个 FP16 元素进行归约。

\[
W=128,\quad V=32
\]

因此：

\[
C_{reduce}=32+7+5+C_{startup}
\]

这是一个相对粗粒度的模型，主要反映数据规模和归约树深度。

当前公式没有直接区分归约轴布局、非连续访存和不同 lowering 策略造成的成本差异。

---

## 4.4 数据搬运模型

代码位置：[HardwareConfig.cpp:1361](./third_party/ascend/costmodel/lib/AscendModel/Analysis/HardwareConfig.cpp:1361)。

数据搬运采用基于路径带宽的模型。

\[
T_{transfer}=\frac{Bytes}{Bandwidth}
\]

\[
\boxed{
C_{transfer}=
\left\lceil
T_{transfer}\times Frequency
\right\rceil
}
\]

带宽查询接口为：

```cpp
lookupBandwidth(
    src,
    dst,
    coreNum,
    bytes
);
```

因此模型可以根据以下因素区分搬运成本：

- 源存储空间。
- 目标存储空间。
- 核数参数。
- 单次搬运的数据包大小。

| 搬运路径 | 硬件资源 |
|---|---|
| HBM → L1 | CubeMTE2 |
| L1 → L0A/L0B | MTE1，计入 Matmul 模型 |
| L0C → HBM | FixPipe |
| HBM → UB | VecMTE2 |
| UB → HBM | MTE3 |

找不到对应带宽时，代码会回退到硬件配置的 HBM 带宽，再回退到默认值。

---

# 五、第三层建模：硬件流水线与基础 Roofline

单算子 cycles 计算出来之后，需要将这些操作组合成 kernel 的执行时间。

这部分是理解整个模型最重要的地方之一。

## 5.1 构建操作依赖图

代码位置：[PipelineAnalysisPass.cpp:1800](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1800)。

从 MLIR 的 SSA 数据依赖构建调度节点。

```cpp
PipelineOp pipelineOp;

pipelineOp.opId = opId;
pipelineOp.hwUnit = getOpHWUnit(op);
pipelineOp.duration = cycles;
pipelineOp.mlirOp = op;
pipelineOp.loopMultiplier = getLoopMultiplier(op);
```

每个节点包含以下信息。

| 属性 | 含义 |
|---|---|
| `opId` | 操作编号 |
| `hwUnit` | 使用的硬件流水线 |
| `duration` | 单次执行周期 |
| `dependsOn` | 前驱操作 |
| `loopMultiplier` | 循环执行倍数 |
| `startCycle` | 调度开始时间 |
| `endCycle` | 调度结束时间 |

例如：

```mermaid
flowchart LR
    A[Load A] --> C[Matmul]
    B[Load B] --> C
    C --> D[Cube Store]
    D --> E[Vector Load]
    E --> F[Exp]
    F --> G[Reduce]
    G --> H[Store]
```

## 5.2 流水线调度算法

[PipelineAnalysis.cpp:184](./third_party/ascend/costmodel/lib/AscendModel/Analysis/PipelineAnalysis.cpp:184) 实现调度逻辑。

每个操作的开始时间受到两种约束：

1. 所有依赖操作已经完成。
2. 所需要的硬件资源已经空闲。

对应公式为：

\[
Start_i=
\max\left(
Available_{unit(i)},
\max_{j\in pred(i)}End_j
\right)
\]

\[
End_i=Start_i+Duration_i
\]

这个模型允许不同硬件资源并行执行，同一流水线上的操作依次执行。

## 5.3 循环次数建模

对于 `scf.for`，模型使用以下信息推导循环次数：

- 循环的上下界和步长。
- Runtime 标量参数绑定。
- Program ID 绑定。
- 显式提供的循环次数覆盖参数。

嵌套循环会形成执行倍数。

\[
C_{op,total}=C_{op}\times\prod_{l\in loops}TripCount_l
\]

例如：

```python
for i in range(8):
    for j in range(4):
        acc = tl.dot(a, b, acc)
```

对应 Matmul 操作的执行倍数为 32。

动态循环次数无法推导时，当前 PipelineAnalysisPass 会报告错误，交由上层评分失败处理逻辑接管。

## 5.4 基础 Roofline 总耗时

**这里需要特别关注，当前模型最终使用的基础耗时来自各硬件资源的累计工作量，而调度器计算出的单次 DAG makespan 主要作为诊断结果保存。**

代码位置：[PipelineAnalysisPass.cpp:1845](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1845)。

首先对每条硬件流水线累计工作量。

\[
C_u=\sum_{i\in u}Duration_i\times LoopMultiplier_i
\]

### Cube 路径

\[
\boxed{
C_C=\max(C_{Cube},C_{CubeMTE2},C_{FixPipe})
}
\]

### Vector 路径

如果硬件配置表示 VecMTE2 和 MTE3 互斥：

\[
C_{transfer,V}=C_{VecMTE2}+C_{MTE3}
\]

否则：

\[
C_{transfer,V}=\max(C_{VecMTE2},C_{MTE3})
\]

然后：

\[
\boxed{
C_V=\max(C_{Vector},C_{transfer,V})
}
\]

### Kernel 基础周期

\[
\boxed{
C_{base}=\max(C_C,C_V)
}
\]

这本质上是一个**多硬件资源的吞吐量上界模型**，假设各条可并行流水线能够充分重叠。

### 举例

假设一个融合算子的资源统计如下，数值仅用于说明公式。

| 硬件资源 | Cycles |
|---|---:|
| Cube | 10000 |
| CubeMTE2 | 6000 |
| FixPipe | 2000 |
| Vector | 8000 |
| VecMTE2 | 5000 |
| MTE3 | 4000 |

假设 Vector 读写互斥。

```text
Cube Path   = max(10000, 6000, 2000)
            = 10000

Vector Path = max(8000, 5000 + 4000)
            = 9000

Base Cycles = max(10000, 9000)
            = 10000
```

所有资源串行相加为 35000 cycles，基础模型预测为 10000 cycles。

这里隐含了较强的流水重叠假设。后续三种优化模型主要用来补充缓冲容量、同步、等待和流水重叠变化带来的影响。

---

# 六、第四层建模：TileMix 优化收益

代码位置：[estimateTileMix:1496](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1496)。

这是近期新增的第一类编译优化模型。

## 6.1 建模目标

TileMix 通过进一步切分 Cube 或 Vector 侧的 tile，改变单次处理的数据规模。

主要影响：

- L0C 容量压力。
- UB 容量压力。
- Workspace 搬运压力。
- 循环控制开销。
- 外部同步开销。

模型需要判断进一步分块能否带来净收益。

## 6.2 输入特征

模型从 TTIR 和编译参数中提取：

| 特征 | 含义 |
|---|---|
| `tile_mix_cube_loop` | Cube 侧 TileMix 选择 |
| `tile_mix_vector_loop` | Vector 侧 TileMix 选择 |
| `cubeWorkspaceBytes` | Cube 侧 Workspace 数据量 |
| `vectorWorkspaceBytes` | Vector 侧 Workspace 数据量 |
| `cubeSegmentCount` | Cube 分段数 |
| `vectorSegmentCount` | Vector 分段数 |
| `L0CBytes` | L0C 可用容量 |
| `UBBytes` | UB 可用容量 |

存在编译器 Pass Summary 时，优先使用实际优化结果。缺少 Summary 时，通过 TTIR 特征进行推断。

## 6.3 核心方法：容量溢出压力模型

核心函数为 [overflowTransferCycles:482](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:482)。

设：

- \(B\) 为总数据量。
- \(L\) 为目标存储容量。
- \(S\) 为分段数。
- \(C_t\) 为基础搬运周期。

分段之后，每一段的数据量为：

\[
B_{seg}=\left\lceil\frac{B}{S}\right\rceil
\]

容量溢出的数据量：

\[
B_{overflow}=\max(0,B_{seg}-L)\times S
\]

对应的搬运压力：

\[
\boxed{
P(S)=
\left\lceil
\frac{B_{overflow}}{B}\times C_t
\right\rceil
}
\]

分块收益通过前后压力差计算。

\[
\Delta C_{pressure}=P(S)-P(1)
\]

### 示例

假设：

```text
Workspace = 512 KB
UB        = 192 KB
Transfer  = 10000 cycles
```

| 分段数量 | 每段大小 | 总溢出量 | 压力周期 |
|---:|---:|---:|---:|
| 1 | 512 KB | 320 KB | 6250 |
| 2 | 256 KB | 128 KB | 2500 |
| 4 | 128 KB | 0 KB | 0 |
| 8 | 64 KB | 0 KB | 0 |

从 1 段增加到 4 段会消除模型中的容量溢出压力。继续增加到 8 段时，容量收益已经饱和，额外的循环控制开销仍会增加。

## 6.4 最终收益计算

Cube 和 Vector 分别计算分块前后的压力差，然后重新计算瓶颈路径。

\[
C'_{base}=
\max(C_C+\Delta C_C,C_V+\Delta C_V)
\]

\[
\boxed{
\Delta C_{TileMix}
=
C'_{base}-C_{base}
+\Delta C_{sync}
+\Delta C_{control}
}
\]

其中额外控制开销与新增 segment 数量相关。

这个设计能够表达一个很重要的现象：**优化非瓶颈流水线时，单条流水线的工作量减少，整个 kernel 可能仍然没有明显加速。**

---

# 七、第五层建模：Workspace Multibuffer

代码位置：[estimateWorkspaceMultibuffer:936](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:936)。

这是一个基于有限容量生产者—消费者队列的建模方法。

## 7.1 建模目标

假设 Cube 生产数据，Vector 消费数据。

只有一个 Workspace Buffer 时，Cube 在覆盖旧数据前，需要等待 Vector 完成消费。

```text
单 Buffer

Cube     [C0]      [C1]      [C2]
Vector       [V0]      [V1]      [V2]
```

两个 Buffer 时，可以形成 Ping-Pong 流水。

```text
双 Buffer

Cube     [C0][C1][C2][C3]
Vector       [V0][V1][V2][V3]
```

模型通过计算不同 buffer 数量下的生产者等待时间来估算收益。

## 7.2 推导 Workspace 交接关系

`inferWorkspaceMultibufferEvidence()` 从 TTIR 模型中识别：

- Cube→Vector 数据交接。
- Vector→Cube 数据交接。
- Workspace Buffer Family 数量。
- 每个槽位的数据量。
- 交接迭代次数。
- 生产者尾部计算耗时。

这是前面显式建模跨核搬运的另一个用途。

## 7.3 有限队列调度公式

设：

- \(B\) 为 Buffer 槽位数。
- \(P_i\) 为第 \(i\) 次生产。
- \(Q_i\) 为第 \(i\) 次消费。

第 \(i\) 次生产必须等待：

1. 上一次生产完成。
2. 即将复用的 Buffer 已经被消费者释放。

因此可以抽象为：

\[
Start(P_i)=
\max(End(P_{i-1}),End(Q_{i-B}))
\]

\[
End(P_i)=Start(P_i)+T_P
\]

消费者必须等待对应生产完成以及上一次消费完成。

\[
Start(Q_i)=
\max(End(P_i),End(Q_{i-1}))
\]

\[
End(Q_i)=Start(Q_i)+T_Q
\]

源码还额外处理了生产者交接后的尾部工作。

## 7.4 具体示例

假设：

```text
Cube   = 100 cycles / iteration
Vector = 150 cycles / iteration
循环    = 4 次
```

忽略同步和额外尾部工作。

| Buffer 数量 | 总执行时间 | 相对单 Buffer 收益 |
|---:|---:|---:|
| 1 | 1000 | 0% |
| 2 | 700 | 30% |
| 3 | 700 | 30% |
| 4 | 700 | 30% |

这个例子表明，多缓冲收益会随着流水能够充分重叠而饱和。

## 7.5 最终修正公式

源码以基础 Roofline 作为参考。

\[
C_{queue}=
\max(0,C_{FIFO}(B)-C_{base})
\]

同步开销为：

\[
C_{sync}=
N_{family}\times N_{iter}
\times(C_{set}+C_{wait})
\]

最后：

\[
\boxed{
\Delta C_{Workspace}=C_{queue}+C_{sync}
}
\]

这里有一个容易误解的地方。Workspace Multibuffer 的收益体现为**不同槽位配置之间的等待惩罚减少**。

因为基础 Roofline 已经假设较理想的重叠，模型只需补充有限 Buffer 带来的等待和同步成本。

对于普通的本地 UB Multibuffer，当前 TTIR 缺少充分的生命周期信息，代码会跳过这部分性能修正。

---

# 八、第六层建模：DynamicCV Segment DAG

这是最近这批提交中最复杂、也最值得深入研究的模型。

主要代码：

- [DynamicCVSegment 数据结构](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1037)
- [scheduleDynamicCVSegmentGraph](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1217)
- [estimateDynamicCV](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1389)

## 8.1 为什么需要 DynamicCV 专用模型

基础 Roofline：

\[
C_{base}=\max(Cube,Vector)
\]

只能表达资源充分重叠时的吞吐量。

Workspace Multibuffer 可以表达相对简单的跨核生产者—消费者交接。

而实际的融合算子，尤其是 FlashAttention，可能存在多次交替的 Cube 和 Vector 计算。

```text
Cube QK
    ↓
Vector Softmax
    ↓
Cube PV
    ↓
Vector Update
```

不同迭代之间还可能存在：

- 同核数据依赖。
- 跨核数据依赖。
- Load 和计算之间的数据依赖。
- 缓冲槽位复用依赖。
- 硬件资源互斥。

DynamicCV 模型使用展开后的 Segment DAG 来描述这些关系。

## 8.2 整体算法

```mermaid
flowchart TD
    A[TTIR 操作依赖图] --> B[构建 DynamicCV Segment Graph]
    B --> C[获取每段执行周期和循环次数]
    C --> D[按迭代次数展开节点]

    D --> E[DynamicCV Off]
    D --> F[DynamicCV On]

    E --> G[添加迭代间 Barrier]
    F --> H[添加有限队列容量依赖]

    G --> I[资源约束调度]
    H --> J[资源约束调度]

    I --> K[Off Makespan]
    J --> L[On Makespan]

    L --> M[同步及控制开销]
    K --> N[计算前后周期差]
    M --> N
```

## 8.3 三类 Buffer 队列

模型将依赖关系分为三类。

| 队列 | 作用 | 对应配置 |
|---|---|---|
| Intra | 同侧计算流水之间的缓冲 | `buf_slot_num_of_veccore` |
| Inter | Cube 和 Vector 跨核交接 | `buf_slot_num_of_crosscore` |
| Load | Load 与后续计算之间的缓冲 | `buf_slot_num_of_gm` |

分类逻辑见 [classifyDynamicCVQueue:1090](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1090)。

```cpp
if (producer.path != consumer.path)
  return DynamicCVQueue::Inter;

if (isDynamicCVLoadResource(producer.resource))
  return DynamicCVQueue::Load;

return DynamicCVQueue::Intra;
```

这使模型可以分别评估不同类型 Buffer 深度对流水重叠的影响。

## 8.4 DynamicCV Off 建模

关闭 DynamicCV 时，模型添加迭代之间的 Barrier。

上一轮所有节点完成后，下一轮才允许开始。

```mermaid
flowchart LR
    subgraph Iter0
        A0[Load0] --> B0[Cube0] --> C0[Vector0]
    end

    C0 --> X[Barrier]

    subgraph Iter1
        A1[Load1] --> B1[Cube1] --> C1[Vector1]
    end

    X --> A1
```

这个参考调度能够恢复基础 `max(Cube, Vector)` 公式忽略的迭代间等待。

## 8.5 DynamicCV On 建模

开启 DynamicCV 后，模型允许不同迭代之间重叠执行，同时增加 Buffer 容量约束。

假设 Buffer 数量为 2。

```mermaid
flowchart LR
    P0[Producer 0] --> P1[Producer 1]
    P1 --> P2[Producer 2]
    P2 --> P3[Producer 3]

    P0 --> C0[Consumer 0]
    P1 --> C1[Consumer 1]
    P2 --> C2[Consumer 2]
    P3 --> C3[Consumer 3]

    C0 --> C1 --> C2 --> C3

    C0 -.释放 Slot 0.-> P2
    C1 -.释放 Slot 1.-> P3
```

生产第 2 号数据时，需要等待第 0 号数据被消费完。

核心依赖约束为：

\[
\boxed{
Consumer(i-B)\rightarrow Producer(i)
}
\]

代码位置：[PipelineAnalysisPass.cpp:1297](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1297)。

这是 DynamicCV 建模最重要的机制。

Buffer 深度通过修改 DAG 中的依赖边，直接改变关键路径长度。

## 8.6 DAG 中的约束类型

整个展开图至少包含以下约束。

| 约束 | 说明 |
|---|---|
| Data Dependency | 生产者完成，消费者才能读取 |
| Resource Dependency | 同一硬件流水线依次执行 |
| Order Dependency | 保留必要的操作顺序 |
| Intra Capacity | 同侧缓冲复用约束 |
| Inter Capacity | 跨核缓冲复用约束 |
| Load Capacity | Load 缓冲复用约束 |
| Iteration Barrier | 关闭流水优化时的迭代屏障 |

模型求解这些约束下的完成时间，即 Makespan。

\[
C_{makespan}=\max_{i\in Nodes}End_i
\]

## 8.7 DynamicCV 收益计算

源码分别计算：

```cpp
off = scheduleDynamicCVSegmentGraph(
    graph, false, {1, 1, 1}, ...);

on = scheduleDynamicCVSegmentGraph(
    graph, true,
    {intraCacheCount,
     interCacheCount,
     loadCacheCount},
    ...);
```

同步开销：

\[
C_{sync}=
N_{crossCoreEdges}\times N_{iter}
\times(C_{set}+C_{wait})
\]

控制开销采用展开节点数进行近似。

\[
C_{control}=N_{nodes}
\]

最终计算：

\[
C_{off}=Makespan_{off}
\]

\[
C_{on}=Makespan_{on}+C_{sync}+C_{control}
\]

\[
\boxed{
\Delta C_{DynamicCV}=C_{on}-C_{off}
}
\]

还有一个非常关键的参考基线修正项：

\[
\boxed{
\Delta C_{reference}=C_{off}-C_{base}
}
\]

因此，当 DynamicCV 模型有效并应用时，忽略其他独立优化项：

\[
\begin{aligned}
C_{final}
&=C_{base}+\Delta C_{reference}
+\Delta C_{DynamicCV}\\
&=C_{base}+(C_{off}-C_{base})\\
&\quad +(C_{on}-C_{off})\\
&=C_{on}
\end{aligned}
\]

也就是说，**有效的 DynamicCV Segment DAG 最终能够用更具体的调度结果替换基础 Roofline 时间。**

这一点比简单地给基础耗时乘一个经验加速系数更有解释性。

## 8.8 当前默认开关

需要特别注意，当前版本的 DynamicCV Segment DAG 建模默认关闭。

开启方式：

```bash
export ASCEND_COSTMODEL_DYNAMIC_CV_SEGMENT_DAG_MODEL=1
```

代码位置：[PipelineAnalysisPass.cpp:783](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:783)。

同时需要传入相应的编译参数，例如：

```text
enable_dynamic_cv_pipeline=true
compile_on_910_95=true
intra_cache_num=3
inter_cache_num=1
load_cache_num=1
```

模型还会检查目标硬件、混合 Cube/Vector 图是否成立、编译器是否实际应用该优化、展开规模是否超过限制。

因此，仅修改 Buffer 数量时，需要确认建模开关和模型有效性，否则多个配置可能获得相同的预测时间。

---

# 九、最终时间如何汇总

最终汇总逻辑位于 [PipelineAnalysisPass.cpp:1880](./third_party/ascend/costmodel/lib/AscendModel/Transforms/PipelineAnalysisPass.cpp:1880)。

```cpp
const int64_t adjustedCycles =
    baseRooflineTotalCycles
    + tileMixDeltaCycles
    + workspaceMultibufferDeltaCycles
    + dynamicCVReferenceDeltaCycles
    + dynamicCVDeltaCycles;
```

对应最终模型：

\[
\boxed{
C_{final}=C_{base}
+\Delta C_{TileMix}
+\Delta C_{Workspace}
+\Delta C_{CVRef}
+\Delta C_{DynamicCV}
}
\]

其中各项受到适用条件和开关控制。

| 模型项 | 建模内容 | 可能影响 |
|---|---|---|
| Base Roofline | 硬件资源工作量 | 基础周期 |
| TileMix | 分块调整产生的容量压力和控制开销 | 增加或减少 |
| Workspace | 有限缓冲造成的等待和同步 | 增加 |
| CV Reference | 恢复基础模型忽略的迭代依赖 | 修正基线 |
| DynamicCV | 动态流水调度收益及同步成本 | 增加或减少 |

Workspace Multibuffer 和有效的 DynamicCV 优化不会同时计算两份优化增量，这是代码中显式处理的互斥关系。

最后通过硬件时钟频率将 cycles 转换为微秒。

\[
\boxed{
Latency_{\mu s}=
\frac{C_{final}}{Frequency_{GHz}\times1000}
}
\]

代码位置：[triton_ascend.cc:550](./third_party/ascend/triton_ascend.cc:550)。

---

# 十、TTIR 性能模型与 UB 模型如何配合

当前项目有两套职责不同的模型。

| 对比项 | TTIR 性能模型 | UB 容量模型 |
|---|---|---|
| 目标 | 预测执行时间 | 预测 UB 峰值占用 |
| 输入 IR | 优化后的 TTIR | PlanComputeBlock IR |
| 实现语言 | C++ / MLIR | Python |
| 核心方法 | 解析公式、资源模型、DAG 调度 | Buffer Family、生命周期、内存规划 |
| 输出 | Cycles、Latency | Bytes |
| 使用阶段 | 候选排序 | 容量预算与候选筛选 |

两者在 autotune 中组合使用。

```mermaid
flowchart TD
    A[候选 Config 集合] --> B[Early Prune]
    B --> C[生成各候选 TTIR]

    C --> D[TTIR 性能预测]
    C --> E[按配置族选择基线]

    E --> F[获取编译器 UB 峰值]
    F --> G[UB 增量模型]

    D --> H[综合排序]
    G --> H

    H --> I[Top-K 候选]
    I --> J[实际编译]
    J --> K{实际 UB 峰值满足预算}

    K -->|是| L[NPU 实测]
    K -->|否| M[淘汰或尝试后备候选]

    L --> N[最佳 Config]
```

例如搜索：

```python
BLOCK_M = [64, 128]
BLOCK_N = [64, 128]

buf_slot_num_of_veccore = [1, 2, 3]
UB_multibuffer = [1, 2, 3, 4]
```

共有：

\[
2\times2\times3\times4=48
\]

个候选配置。

TTIR 模型负责预测这些配置的执行时间，UB 模型负责预测这些配置能否满足资源预算。

实际接入方式：

```python
prune_configs_by = {
    "costmodel": {
        "top_k": 0.25,
        "ub_budget_bytes": 224 * 1024,
        "ub_margin_bytes": 4 * 1024,
        "vf_merge_level": 0,
    }
}
```

相关实现：[costmodel_runtime.py:375](./third_party/ascend/backend/runtime/costmodel_runtime.py:375)。

其中：

- 等价模型输入的候选会尽量保留在同一组。
- UB 预算内候选优先进入短名单。
- 部分预测不确定的候选仍有实测机会。
- 预测失败时保留回退搜索能力。
- 最终结果由实际 benchmark 选择。

---

# 十一、当前模型的能力边界

结合代码实现，我认为有以下几个值得关注的问题。

## 11.1 基础 Roofline 对流水重叠的假设偏乐观

虽然已经构建了 SSA DAG，但基础最终时间主要使用：

\[
\max(CubePath,VectorPath)
\]

对于以下执行逻辑：

```text
Cube → Vector → Cube → Vector
```

存在严格的串行数据依赖时，实际执行时间可能显著高于两个资源累计时间的最大值。

新增 DynamicCV Segment DAG 对符合条件的场景进行了补偿，但其默认开关以及适用范围会限制覆盖面。

## 11.2 Grid 和多核调度建模仍然有限

当前 `_materialize_costmodel_input()` 中有如下逻辑：

```python
bindings[f"pid_{dim}"] = 0
```

当 TTIR 使用 `tt.get_num_programs` 时，会进一步绑定 grid 维度。

这意味着自动评分主要使用 PID 0 作为代表性 program。

在当前分析到的最终汇总路径中，没有看到完整的以下建模：

- 不同 program 工作量分布。
- 多核任务分配。
- Grid wave 数量。
- 尾核负载不均衡。
- 多核并发带宽竞争。

因此，涉及不同 Block Size 导致 grid 大小显著改变的场景，单 program 时间排序与完整 kernel 时间排序之间可能存在偏差。

## 11.3 普通 UB Multibuffer 的性能收益尚未充分建模

这是当前分支中比较明显的一个缺口。

例如：

```python
multibuffer_mode = {
    "ub": 1,
    "gm": 1,
    "l1": 1,
    "l0c": 1,
}
```

与：

```python
multibuffer_mode = {
    "ub": 3,
    "gm": 1,
    "l1": 1,
    "l0c": 1,
}
```

两个配置可能：

- 产生相同 TTIR。
- 得到相同的性能预测。
- 拥有不同的 UB 峰值。
- 具有不同的实际流水重叠效果。

原因是普通 Local Buffer 的生命周期和实际复用关系需要更低层 IR 才能可靠获得。

当前实现对此有明确的跳过逻辑：

```cpp
"local_buffer_only_not_proven_in_ttir"
```

因此目前 UB 模型能够辅助资源筛选，但仍无法完全解决不同本地多缓冲数量的性能排序问题。

## 11.4 Vector 模型对实际指令序列的表达有限

当前多数 Vector 操作采用：

\[
Repeat\times InstructionCycles+Startup
\]

这种方法能够反映基础计算开销，但对以下因素的描述较弱：

- Vector 指令融合。
- VF Fusion。
- Broadcast 和特殊布局转换。
- 非连续访存。
- Mask、尾块。
- Reduce 实际 lowering 方式。
- 中间结果消除。
- 指令级流水重叠。

这些优化通常在 TTIR 后续阶段才完全确定。

## 11.5 TileMix 与 DynamicCV 的联合收益仍是增量组合

最终公式通过增加多个 Delta 来计算结果。

TileMix 主要在资源工作量和容量压力上建模，DynamicCV 在 Segment DAG 上建模。

这意味着 TileMix 切分后引起的以下变化，没有完全通过统一的变换后 DAG 重新求解：

- Segment 拓扑变化。
- 每段执行周期变化。
- Buffer 生命周期变化。
- 跨核交接次数变化。
- 各类队列之间的竞争变化。

因此多个编译优化同时开启时，模型存在交互效应估算偏差的可能。

---

# 十二、建模方法总结

将当前所有 TTIR 模型按数学方法归类，可以得到下表。

| 建模对象 | 使用方法 | 核心公式或机制 |
|---|---|---|
| Cube | 分块吞吐量模型 | 首块预热 + max(搬运, 计算) |
| Vector | 指令周期查表 | Repeat × 指令周期 |
| Reduce | 树形归约模型 | 向量数量 + log₂ 归约深度 |
| Memory | 带宽模型 | Bytes / BW |
| Loop | 静态及参数化分析 | 单次成本 × Trip Count |
| Hardware Pipeline | 资源约束调度 | max(依赖完成时间, 资源空闲时间) |
| Base Roofline | 多资源吞吐量模型 | max(CubePath, VectorPath) |
| TileMix | 容量压力差分模型 | 切分前后溢出成本差 |
| Workspace Multibuffer | 有限 FIFO 模型 | 生产者等待消费者释放槽位 |
| DynamicCV | 资源约束 DAG 调度 | 数据依赖 + 容量依赖 + Makespan |
| UB | 基线增量模型 | 编译器峰值 + 预测增量 |
| Autotune | 排序及预算约束搜索 | Top-K + 实测 |

**从模型演进的角度看，这批提交的核心是将已有的硬件操作级成本模型，扩展为能够感知编译器调度策略的性能模型。**

其中有三个层次：

1. **算子建模**解决每个操作需要多少时间。
2. **流水建模**解决多个操作能够重叠多少时间。
3. **编译优化建模**解决改变 Tile、Buffer 数量和调度策略之后，整个流水线能够节省多少时间。

如果后续重点是研究 A5 平台上的融合算子、FlashAttention 和多缓冲搜索，我认为最值得深入研究的是 **DynamicCV Segment DAG、普通 UB 多缓冲性能建模，以及多核 Grid 调度模型**。这三部分直接影响当前候选配置的排序区分能力。

以上分析基于当前 HEAD 的源码静态阅读。此前提到的 `upstream/feature/simd-simt-compile-mode` 分支中的 SIMD/SIMT 路线选择模型属于另一套实现，本次未将其混入当前 TTIR 调度模型。文中的数值示例用于解释计算方法，尚未通过 NPU 实测验证预测误差。

> 目前在ub层面的建模是怎样的，config的状态空间又包含了哪些？如果有必要你可以fetch远程分支wyz来查看是否有更新

<details><summary>2 previous messages</summary>

> 我会先核对 `wyz` 远端分支，再沿着 UB 模型和 autotune 的调用链，区分模型能预测的参数、搜索时实际枚举的参数，以及编译器最终检查的条件。
>
> 已确认 `wyz/ub_cost` 与当前 HEAD 一致。代码里有个重要区别：UB 模型能一次算出 12 个点，autotune 只会评估传入的候选。我会用仓库测试样例核对每个点的增量。
</details>

我已经 fetch 了 `wyz` 远端，确认 `wyz/ub_cost` 最新提交仍然是 `9ef052298`，与当前 HEAD 一致。

目前这套 UB Cost Model 的核心思路是**基于 PlanComputeBlock IR 的参数化 UB 增量建模，结合一次真实编译获得的基线，预测同一算子不同 Buffer 配置下的 UB 峰值占用**。

先给出几个关键结论：

- UB 模型的独立参数空间目前只有 **2 个维度、12 种组合**。
- 支持 DynamicCV 的核内 Buffer 数量和普通 UB Multibuffer 数量。
- Tile Shape 可以作为外层搜索参数，每种不同的 IR 配置族需要独立建立模型。
- 当前 UB 增量公式是线性可分离的，两个参数之间的交互修正项为 0。
- 已经实现了部分生命周期和内存复用分析，但尚未形成完整的 PlanMemory 等价预测。
- 预测结果用于候选排序，最终 UB 合法性由 BiSheng 编译器确认。

---

# 一、UB 建模整体架构

## 1.1 UB 模型位于哪个编译阶段

与前面分析的 TTIR 性能模型相比，UB 模型获取信息的阶段更靠后。

```mermaid
flowchart TD
    A[Triton Python Kernel] --> B[TTIR]
    B --> C[TTIR 优化]
    C --> D[TritonToLinalg]
    D --> E[DynamicCV Pipeline]
    E --> F[PlanComputeBlock]
    F --> G[后续 Buffer 变换]
    G --> H[Bufferization]
    H --> I[PlanMemory]
    I --> J[BiSheng 编译结果]

    C --> K[TTIR 性能模型]
    F --> L[UB 结构分析模型]
    J --> M[真实 UB 基线]

    L --> N[预测 UB 增量]
    M --> O[预测绝对 UB 占用]
    N --> O

    K --> P[Autotune]
    O --> P

    style F fill:#f9d976,color:#222
    style L fill:#b5e7c5,color:#222
    style O fill:#b5e7c5,color:#222
```

UB 模型选择 `PlanComputeBlock` 之后的 IR 作为输入，是因为这个阶段已经具有部分硬件调度语义：

- 哪些操作属于 Cube，哪些属于 Vector。
- 哪些操作处于同一个 Compute Block。
- 不同 Compute Block 之间的数据依赖。
- GM Load、Store 的来源和目标。
- Tensor 和 Memref 的形状、数据类型。
- 循环结构及跨迭代依赖。
- DynamicCV 的 Buffer 配置。

这些信息能够帮助模型推断后续编译器将创建哪些 Buffer，以及哪些 Buffer 会被多重化。

## 1.2 代码模块组织

核心代码位于 [third_party/ascend/costmodel/ub](./third_party/ascend/costmodel/ub)。

```text
costmodel/ub/
├── cost_model.py                # 模型统一入口
├── model_types.py               # 核心数据结构
├── memory_planner.py            # 简化版内存规划器
├── a5_profile.json              # A5 编译器及硬件参数
├── baseline_certificate.schema.json
├── benchmark.py
├── cli.py
│
└── stages/
    ├── prepare_input.py          # 输入准备
    ├── validate_context.py       # 编译环境及配置校验
    ├── build_ir_graph.py         # IR 图构建
    ├── analyze_dynamic_cv.py     # DynamicCV Buffer 分析
    ├── analyze_buffer_families.py # 普通 Buffer 分类
    ├── buffer_geometry.py        # 物理尺寸及对齐
    ├── build_parametric_model.py # 参数化模型构建
    └── evaluate.py               # 配置评估
```

模型内部可以拆分为两个阶段。

```mermaid
flowchart LR
    subgraph Prepare[离线结构分析 一次执行]
        A[PlanComputeBlock IR] --> B[IRGraph]
        B --> C[Dynamic Buffer 分析]
        B --> D[Ordinary Buffer 分析]
        C --> E[PreparedCostModel]
        D --> E
    end

    subgraph Evaluate[参数评估 多次复用]
        E --> F[输入 d 和 m]
        F --> G[计算各部分 UB 增量]
        G --> H[叠加真实基线]
        H --> I[预测 UB 峰值]
    end
```

对应 Python API：

```python
model = UbCostModel()

prepared = model.prepare(plan_ir)

result = model.evaluate(
    prepared,
    intra_cache_num=3,
    multibuffer_num=4,
)

results = model.evaluate_all(prepared)
```

结构分析只需要进行一次，后续 12 个状态可以复用同一个 `PreparedCostModel`。

---

# 二、Config 的状态空间

这是当前模型最重要的设计约束。

## 2.1 UB 模型直接支持的参数空间

目前模型只有两个自变量。

| 参数 | 模型变量 | 取值范围 | 状态数 |
|---|---|---|---:|
| `buf_slot_num_of_veccore` | \(d\)，`intra_cache_num` | 1、2、3 | 3 |
| `multibuffer_mode["ub"]` | \(m\)，`multibuffer_num` | 1、2、3、4 | 4 |

状态空间为：

\[
\boxed{
\mathcal S_{UB}
=
\{1,2,3\}\times\{1,2,3,4\}
}
\]

总状态数：

\[
|\mathcal S_{UB}|=3\times4=12
\]

完整的状态矩阵如下。

| DynamicCV \ UB Multibuffer | m=1 | m=2 | m=3 | m=4 |
|---|---|---|---|---|
| **d=1** | **(1,1) 基线** | (1,2) | (1,3) | (1,4) |
| **d=2** | (2,1) | (2,2) | (2,3) | (2,4) |
| **d=3** | (3,1) | (3,2) | (3,3) | (3,4) |

源码中直接枚举了这些状态。

[evaluate.py:248](./third_party/ascend/costmodel/ub/stages/evaluate.py:248)

```python
for intra_cache_num in range(1, 4):
    for multibuffer_num in range(1, 5):
        evaluate_configuration(...)
```

超出这些取值范围时，模型会抛出 `UnsupportedModelError`。

## 2.2 两个参数分别控制什么

### 参数 d：DynamicCV 核内缓冲深度

```python
buf_slot_num_of_veccore = d
```

控制 DynamicCV 中符合条件的 Vector 核内跨 Compute Block 数据交接所使用的 Buffer 数量。

例如：

```text
Vector Compute Block A
          │
          │ 中间 Tensor
          ▼
Vector Compute Block B
```

对于一个大小为 16 KiB 的 Dynamic Buffer：

| d | Buffer 占用 | 相对基线增量 |
|---:|---:|---:|
| 1 | 16 KiB | 0 |
| 2 | 32 KiB | 16 KiB |
| 3 | 48 KiB | 32 KiB |

增加 d 可以为跨迭代流水提供更多可复用槽位。

### 参数 m：普通 UB Multibuffer 数量

```python
multibuffer_mode = {
    "ub": m,
    "gm": 1,
    "l1": 1,
    "l0c": 1,
}
```

控制符合普通 Multibuffer 变换条件的 UB Buffer 副本数量。

典型场景包括满足条件的 Vector Load、Store 等本地缓冲。

假设一个普通 Buffer 为 8 KiB：

| m | Buffer 占用 | 相对基线增量 |
|---:|---:|---:|
| 1 | 8 KiB | 0 |
| 2 | 16 KiB | 8 KiB |
| 3 | 24 KiB | 16 KiB |
| 4 | 32 KiB | 24 KiB |

**d 和 m 分别作用于不同来源的 Buffer Family。** 当前模型对这两类 Buffer 独立计算增量。

---

## 2.3 其他配置参数是否支持搜索

这里需要区分模型的自由变量和模型成立所要求的固定条件。

实际接入判断位于 [costmodel_runtime.py:276](./third_party/ascend/backend/runtime/costmodel_runtime.py:276)。

```python
def ub_model_coordinates(options):
    if (
        not options.enable_dynamic_cv_pipeline
        or options.vf_merge_level != 0
        or not options.multibuffer
        or options.buf_slot_num_of_crosscore != 1
        or options.buf_slot_num_of_gm != 1
        or options.set_workspace_multibuffer not in (None, 0)
        or options.enable_preload is not False
        or options.enable_ubuf_saving
    ):
        return None
```

当前参数约束如下。

| 配置参数 | 模型支持值 | 是否为 UB 模型自由变量 |
|---|---|---|
| `buf_slot_num_of_veccore` | 1～3 | ✅ |
| `multibuffer_mode["ub"]` | 1～4 | ✅ |
| `buf_slot_num_of_crosscore` | 1 | 固定 |
| `buf_slot_num_of_gm` | 1 | 固定 |
| `multibuffer_mode["gm"]` | 1 | 固定 |
| `multibuffer_mode["l1"]` | 1 | 固定 |
| `multibuffer_mode["l0c"]` | 1 | 固定 |
| `set_workspace_multibuffer` | None 或 0 | 固定 |
| `enable_dynamic_cv_pipeline` | True | 固定 |
| `multibuffer` | True | 固定 |
| `enable_preload` | False | 固定 |
| `enable_ubuf_saving` | False | 固定 |
| `vf_merge_level` | 0 | 固定 |
| `BLOCK_M/N/K` | 由 Kernel 决定 | 外层搜索 |
| `num_stages` | 示例使用 None | 编译选项，需解析后满足上述约束 |

当这些固定条件不满足时，`ub_model_coordinates()` 返回 `None`，对应配置仍可参加 autotune 和实际 UB 预算检查，但无法复用当前增量预测模型。

---

## 2.4 完整的 autotune 状态空间

假设针对 FlashAttention 搜索：

```python
BLOCK_M = [64, 128]
BLOCK_N = [64, 128]
BLOCK_K = [64, 128]

d = [1, 2, 3]
m = [1, 2, 3, 4]
```

那么总状态空间为：

\[
\mathcal S=
\mathcal S_{Tile}
\times
\mathcal S_{DynamicCV}
\times
\mathcal S_{Multibuffer}
\]

\[
|\mathcal S|=2\times2\times2\times3\times4=96
\]

```mermaid
flowchart TD
    A[96 个候选 Config] --> B[8 个 Tile 配置族]

    B --> C1[64,64,64]
    B --> C2[64,64,128]
    B --> C3[其他配置族]
    B --> C4[128,128,128]

    C1 --> D1[编译基线 1,1]
    C2 --> D2[编译基线 1,1]
    C4 --> D4[编译基线 1,1]

    D1 --> E1[预测 12 个状态]
    D2 --> E2[预测 12 个状态]
    D4 --> E4[预测 12 个状态]
```

在每个 Tile 产生独立配置族，并且所有候选都满足建模要求的假设下，8 次基线编译可以为 96 个配置提供 UB 预测。

实际选入 Top-K 的配置还需要继续编译验证。

值得注意的是，现有 autotune 代码不会自动补齐 12 个状态，它只处理用户提供的 Config 集合。

例如当前的 [smoke_ub_budget_autotune.py:37](./third_party/ascend/unittest/costmodel_ut/smoke_ub_budget_autotune.py:37) 只传入三个状态：

```python
(d, m) = [
    (3, 4),
    (2, 2),
    (1, 1),
]
```

---

# 三、UB 占用的具体建模方法

## 3.1 总体数学公式

这是整套 UB 模型最核心的部分。

设：

- \(U_{11}\) 为 `(d=1,m=1)` 的真实编译器 UB 峰值。
- \(D\) 为所有可变 DynamicCV Buffer 的单份物理大小之和。
- \(M\) 为所有普通 Multibuffer Buffer 的单份物理大小之和。
- \(I(d,m)\) 为两个参数之间的交互修正项。

一般形式为：

\[
U(d,m)=U_{11}
+\Delta U_D(d)
+\Delta U_M(m)
+I(d,m)
\]

根据当前源码中的实际参数：

```python
DYNAMIC_SELECTOR_EFFECTIVE_COUNTS = (1, 2, 3)
```

以及：

```python
ordinary_steps = (ordinary_step,) * 3

coupled = tuple(
    (0, 0, 0, 0) for _ in range(3)
)
```

当前模型可以直接化简为：

\[
\boxed{
U(d,m)=U_{11}+(d-1)D+(m-1)M
}
\]

也就是说，**目前实现的核心是一个二维线性 UB 增量模型。**

代码依据：

- [validate_context.py:17](./third_party/ascend/costmodel/ub/stages/validate_context.py:17)
- [build_parametric_model.py:59](./third_party/ascend/costmodel/ub/stages/build_parametric_model.py:59)
- [evaluate.py:123](./third_party/ascend/costmodel/ub/stages/evaluate.py:123)

真正复杂的工作集中在如何从 IR 中准确识别 \(D\) 和 \(M\)。

---

# 四、如何计算每个 Buffer 的大小

## 4.1 硬件 Profile

当前硬件配置文件：

[a5_profile.json](./third_party/ascend/costmodel/ub/a5_profile.json)

核心参数如下：

```json
{
  "target_prefix": "Ascend950",
  "aiv_subblock_factor": 2,
  "aiv_tiling_dimension": 0,
  "gm_load_vector_buffer_count": 2,
  "gm_load_cube_buffer_count": 1,
  "ub_capacity_bytes": 253952,
  "ub_alignment_bytes": 32
}
```

| 参数 | 数值 | 含义 |
|---|---:|---|
| UB Capacity | 248 KiB | 模型 Profile 容量 |
| UB Alignment | 32 B | UB 分配对齐要求 |
| AIV Subblock Factor | 2 | Vector 子块拆分系数 |
| AIV Tiling Dimension | 0 | 沿第 0 维切分 |
| GM Vector Load Count | 2 | 默认预标记的 Vector GM Load Buffer 数 |
| GM Cube Load Count | 1 | Cube GM Load 默认数量 |

这里的 248 KiB 是模型使用的容量配置，而 autotune 中设置的 `ub_budget_bytes` 可以另外指定更小的可用预算。

## 4.2 逻辑 Shape 到物理 Shape

代码位置：[buffer_geometry.py:24](./third_party/ascend/costmodel/ub/stages/buffer_geometry.py:24)。

对于 Vector 操作，模型需要考虑 AIV 子块划分。

```python
physical_shape[0] = logical_shape[0] // 2
```

例如：

```text
tensor<128x128xf16>
```

经过子块划分：

```text
tensor<64x128xf16>
```

单个 AIV 上的实际 Buffer 数据量为：

\[
64\times128\times2=16384B
\]

即 16 KiB。

## 4.3 对齐处理

设物理形状为 \(S\)，元素位宽为 \(b\)。

\[
RawBytes=
\left\lceil
\frac{\prod_i S_i\times b}{8}
\right\rceil
\]

\[
\boxed{
AlignedBytes=
\left\lceil
\frac{RawBytes}{32}
\right\rceil\times32
}
\]

模型后续计算 Dynamic 和 Ordinary 增量时，均使用对齐后的大小。

例如：

| 逻辑 Shape | dtype | AIV 物理 Shape | 单份 UB |
|---|---|---|---:|
| 64×64 | FP16 | 32×64 | 4 KiB |
| 128×64 | FP16 | 64×64 | 8 KiB |
| 128×128 | FP16 | 64×128 | 16 KiB |
| 128×128 | FP32 | 64×128 | 32 KiB |
| 256×128 | FP32 | 128×128 | 64 KiB |

当前 AIV 切分还要求对应维度能够被切分系数整除。

---

# 五、DynamicCV Buffer 是如何识别的

这部分是整个 UB 模型中算法复杂度最高的模块。

核心文件：[analyze_dynamic_cv.py](./third_party/ascend/costmodel/ub/stages/analyze_dynamic_cv.py)。

## 5.1 为什么需要单独分析 DynamicCV Buffer

假设存在如下 IR：

```text
ComputeBlock 1
    %a = load ...
    %b = mul %a
    %c = exp %b

ComputeBlock 2
    %d = add %c
    %e = reduce %d
```

很多 Tensor 都是中间计算结果，但只有需要跨 Compute Block 保存的值，才可能受到 DynamicCV Buffer 数量的影响。

当前模型通过模拟编译器 `UBUsageOpt` 的部分行为，寻找优化后的跨 Block 数据依赖边界。

## 5.2 建模流程

```mermaid
flowchart TD
    A[PlanComputeBlock IR] --> B[提取 SSA Def-Use]
    B --> C[解析循环及跨迭代依赖]
    C --> D[构建带权依赖图]
    D --> E[识别跨 Block 依赖]
    E --> F[选择最小数据量边界]
    F --> G[模拟移动计算前缀]
    G --> H[重新识别跨 Block 的 Vector 值]
    H --> I[DynamicBufferFamily]
    I --> J[物理 Shape 及对齐]
    J --> K[汇总 Dynamic Buffer 大小 D]
```

核心函数如下。

| 函数 | 作用 |
|---|---|
| `_build_broad_dependencies()` | 构建候选依赖关系 |
| `_eligible_loops()` | 选择能够分析的循环 |
| `_analyze_loop_cut()` | 分析循环内部的带权依赖边界 |
| `analyze_dynamic_cv()` | 生成 DynamicBufferFamily |

## 5.3 最小数据量依赖边界

模型会优先寻找跨 Block 传输数据量更小的计算边界。

例如，假设存在以下依赖链，仅用于说明算法。

```mermaid
flowchart LR
    A[Load FP16] -->|16 KiB| B[Cast FP32]
    B -->|32 KiB| C[Exp FP32]
    C -->|32 KiB| D[Reduce]
    D -->|256 B| E[后续计算]
```

不同的 Block 划分方式，可能导致跨 Block 保存的数据量完全不同。

| 候选边界 | 跨 Block 数据量 |
|---|---:|
| Load 之后 | 16 KiB |
| Cast 之后 | 32 KiB |
| Exp 之后 | 32 KiB |
| Reduce 之后 | 256 B |

模型根据实际 SSA 依赖、允许移动的操作和 Block 约束，寻找符合条件且数据量较小的边界。

具体包括：

- 使用 Tensor 逻辑字节数作为依赖权重。
- 将部分 Memref 值的依赖权重视为无限大。
- 处理循环 `iter_args` 与 `yield` 对应关系。
- 模拟将允许移动的计算前缀归入生产者 Block。
- 对重新划分后的跨 Block Vector 值进行去重和归类。

最终生成 `DynamicBufferFamily`。

代码位置：[analyze_dynamic_cv.py:465](./third_party/ascend/costmodel/ub/stages/analyze_dynamic_cv.py:465)。

## 5.4 Dynamic 增量计算

设识别出的 Dynamic Buffer 集合为：

\[
\mathcal D=\{D_1,D_2,\ldots,D_n\}
\]

每个 Buffer 的对齐后大小为 \(Size(D_i)\)。

则：

\[
D=\sum_{i=1}^{n}Size(D_i)
\]

\[
\boxed{
\Delta U_D(d)=(d-1)\sum_iSize(D_i)
}
\]

例如识别出：

| Dynamic Buffer | 物理大小 |
|---|---:|
| Buffer A | 16 KiB |
| Buffer B | 8 KiB |
| Buffer C | 4 KiB |
| 合计 | 28 KiB |

那么：

```text
d=1 → +0 KiB
d=2 → +28 KiB
d=3 → +56 KiB
```

---

# 六、普通 Multibuffer 是如何识别的

核心代码：[analyze_buffer_families.py](./third_party/ascend/costmodel/ub/stages/analyze_buffer_families.py)。

这里的难点在于，有些 Buffer 在编译器前面的 Pass 中已经被指定了多缓冲数量，不能再统一乘以 m。

因此模型对 Buffer 进行了分类。

## 6.1 Buffer 分类

| 分类 | 含义 | 随 d 增长 | 随 m 增长 |
|---|---|---|---|
| DynamicBufferFamily | DynamicCV 跨 Block 缓冲 | ✅ | 否 |
| `ordinary` | 普通 UB Multibuffer 候选 | 否 | ✅ |
| `fixed_gm_load` | 已经指定固定缓冲数量的 GM Load | 否 | 否 |
| `non_ub_cube_gm_load` | Cube 侧 GM Load | 否 | 否 |
| `fixpipe_like` | Fixpipe 类路径 | 否 | 否 |
| 其他固定开销 | 基线中已有的 UB 分配 | 否 | 否 |

其中后几类在增量模型中不会随参数变化增加占用。真实存在的固定 UB 分配由基线吸收。

## 6.2 为什么 GM Load 不能全部乘以 m

这里对应此前的提交：

```text
c21d9a1e9 Handle compiler-packed GM loads in the UB model
```

对于以下依赖：

```text
GM Argument
    ↓
memref.reinterpret_cast
    ↓
memref.copy
    ↓
memref.alloc
    ↓
bufferization.to_tensor
```

编译器的 `MarkGMLoadPass` 可能已经将对应 Vector Buffer 标记为：

```text
multi_buffer = 2
```

后续普通 `MarkMultiBuffer` Pass 遇到已经存在的标记时会跳过。

因此，在默认 A5 Profile 下，一个已经预标记的 16 KiB Vector GM Load Buffer：

| m | 固定 GM Load | 普通 Buffer |
|---:|---:|---:|
| 1 | 32 KiB | 16 KiB |
| 2 | 32 KiB | 32 KiB |
| 3 | 32 KiB | 48 KiB |
| 4 | 32 KiB | 64 KiB |

如果将所有 GM Load 统一乘以 m，会在部分配置上产生明显误差。

模型也支持解析编译器已经打包成 `scope.scope` 的 GM Load，避免不同 Scope 中重名 SSA 值导致的归属错误。

代码位置：[analyze_buffer_families.py:339](./third_party/ascend/costmodel/ub/stages/analyze_buffer_families.py:339)。

## 6.3 Ordinary 增量计算

设普通 Buffer 集合为：

\[
\mathcal M=\{M_1,M_2,\ldots,M_k\}
\]

则：

\[
M=\sum_{j=1}^{k}Size(M_j)
\]

\[
\boxed{
\Delta U_M(m)=(m-1)\sum_jSize(M_j)
}
\]

固定多缓冲、Cube Load 等排除项不会进入这个求和过程。

---

# 七、完整的 12 状态 UB 预测示例

假设分析一个融合算子得到以下结果，数值用于解释模型。

```text
真实编译基线 U11 = 128 KiB

Dynamic Buffer
    Buffer A = 16 KiB
    Buffer B = 8 KiB

Ordinary Buffer
    Buffer C = 16 KiB
    Buffer D = 4 KiB
```

那么：

\[
D=24\ KiB
\]

\[
M=20\ KiB
\]

最终公式：

\[
U(d,m)=128+24(d-1)+20(m-1)
\]

得到如下 UB 占用矩阵。

| d \ m | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| **1** | 128 | 148 | 168 | 188 |
| **2** | 152 | 172 | 192 | 212 |
| **3** | 176 | 196 | 216 | 236 |

单位均为 KiB。

假设用户设置：

```python
ub_budget_bytes = 224 * 1024
ub_margin_bytes = 4 * 1024
```

则候选状态分类如下：

| d \ m | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| **1** | 🟢 128 | 🟢 148 | 🟢 168 | 🟢 188 |
| **2** | 🟢 152 | 🟢 172 | 🟢 192 | 🟢 212 |
| **3** | 🟢 176 | 🟢 196 | 🟢 216 | 🔴 236 |

对于当前线性模型，在一个固定配置族内部还具备单调性：

\[
U(d+1,m)\geq U(d,m)
\]

\[
U(d,m+1)\geq U(d,m)
\]

这个性质描述的是预测值。实际编译器的地址复用、Buffer 合并等行为可能导致真实 UB 峰值出现非线性变化。

---

# 八、如何建立真实编译基线

这是当前 UB 模型能够预测绝对占用的关键。

## 8.1 配置分组

代码位置：[costmodel_runtime.py:363](./third_party/ascend/backend/runtime/costmodel_runtime.py:363)。

分组键主要包含：

```python
ub_group = (
    ttir,
    arg_bindings,
    fixed_options,
)
```

其中 `fixed_options` 构建时排除了：

```python
"buf_slot_num_of_veccore"
"multibuffer_mode"
```

其他编译参数需要保持一致。

因此，真正的配置族由以下信息共同决定：

- 优化后的 TTIR 内容。
- 实际运行时参数绑定。
- 除 d、m 外的编译配置。

即使两个配置的 Tile Shape 相同，其他编译设置或 TTIR 不同，也可能进入不同的配置族。

## 8.2 使用 `(1,1)` 作为 Anchor

代码位置：[_estimate_ub_groups:421](./third_party/ascend/backend/runtime/costmodel_runtime.py:421)。

核心流程可以简化为：

```python
kernel = fn.run(
    *args,
    warmup=True,
    **kwargs,
)

peak_bytes = (
    kernel.metadata.autotune_ub_peak_bits + 7
) // 8

plan_ir = kernel.metadata.autotune_ub_plan_ir

prepared = model.prepare(plan_ir)
results = model.evaluate_all(prepared)
```

然后：

```python
predicted_ub = peak_bytes + delta
```

每个配置族满足以下条件时才会尝试预测：

1. 存在 `(1,1)` 基线配置。
2. 至少包含两个不同的 `(d,m)` 坐标。
3. 基线成功编译并取得 UB 报告。
4. 成功获取 PlanComputeBlock IR。
5. IR 结构受到当前分析器支持。

因此，使用该模型构造 autotune 搜索空间时，每个配置族都需要包含 `(1,1)`。

## 8.3 为什么需要真实基线

UB 的绝对占用还受到许多后续编译行为影响：

- 临时 Tensor 分配。
- Bufferization。
- 地址复用。
- Inplace 合并。
- 对齐与布局转换。
- 编译器插入的辅助 Buffer。
- 固定数量的 GM Load Buffer。

这些因素很难全部从 PlanComputeBlock IR 精确推导。

通过真实基线，模型可以将配置之间相对稳定的开销统一吸收进 \(U_{11}\)，然后只计算参数变化引入的额外成本。

---

# 九、是否已经支持生命周期和地址复用建模

目前项目已经实现了一个简化内存规划器。

代码位置：[memory_planner.py:130](./third_party/ascend/costmodel/ub/memory_planner.py:130)。

其中定义了 `plan_lite()`。

## 9.1 已实现的能力

- 根据 Multibuffer 数量展开 Buffer 副本。
- 合并生命周期区间。
- 判断两个 Buffer 的生命周期是否冲突。
- 计算无复用时的总内存需求。
- 计算同时存活 Buffer 的空间下界。
- 尝试多种 Buffer 排列和地址放置策略。

例如：

```text
时间 ------------------------------------>

Buffer A   [==========]
Buffer B        [==========]
Buffer C                      [========]
```

A 与 C 生命周期不重叠，因此理论上可以使用相同的 UB 地址。

假设三个 Buffer 分别为：

```text
A = 64 KiB
B = 32 KiB
C = 64 KiB
```

则：

```text
无复用总需求 = 160 KiB
允许复用峰值 = 96 KiB
```

简化内存规划器已经具备分析这类问题的部分能力。

## 9.2 当前实际限制

在构造 `PreparedCostModel` 时，有一项非常关键的设置。

[build_parametric_model.py](./third_party/ascend/costmodel/ub/stages/build_parametric_model.py:59)

```python
projected_entry_graph_complete=False
```

说明当前投影得到的内存分配图仍不完整。

实际 `evaluate_configuration()` 主要使用：

```python
predicted_ub = baseline.ub_peak_bytes + total_delta
```

因此当前 autotune 的主要预测路径是**基线增量模型**。`PlanLite` 尚未成为该路径中完整的峰值求解器。

这也是为什么预测超过容量时，仍然不能直接认定编译必然发生 UB Overflow。

后续编译器有可能通过地址复用降低峰值。

---

# 十、UB 模型如何执行剪枝

代码位置：[select_ub_budgeted_configs:394](./third_party/ascend/backend/runtime/costmodel_runtime.py:394)。

设：

- 预算为 \(B\)。
- 安全边界为 \(R\)。
- UB 预测值为 \(\hat U\)。

模型将候选划分为三类。

| 分类 | 条件 | 策略 |
|---|---|---|
| Feasible | \(\hat U+R\le B\) | 优先参与 TTIR 排序 |
| Uncertain | 预测缺失或处于预算边界附近 | 尽量保留验证名额 |
| Over | \(\hat U-R>B\) | 放入低优先级或后备候选 |

例如：

```text
Budget = 224 KiB
Margin = 4 KiB
```

则：

```text
UB ≤ 220 KiB          → Feasible
220 < UB ≤ 228 KiB    → Uncertain
UB > 228 KiB          → Over
```

当 Top-K 至少为 2，并且存在 Uncertain 候选时，模型会尽可能为其保留一个验证位置。

实际编译后，还会检查 BiSheng 报告的 UB 峰值。

```python
if peak_bits > 8 * budget_bytes:
    raise OutOfResources(...)
```

缺少 UB 报告的候选同样无法进入后续实测。

---

# 十一、当前模型实际测试结果

我在本地运行了 [test_ub_model.py](./third_party/ascend/unittest/costmodel_ut/test_ub_model.py) 中的三个单元测试。

```text
Ran 3 tests in 0.002s

OK
```

同时对该测试文件中的实际 PlanComputeBlock 样例调用了 `evaluate_all()`。

该样例包含一个：

```text
tensor<64x64xf16>
```

经过 AIV 拆分：

\[
64\times64\times2/2=4096B
\]

实际返回的 12 个 UB 增量如下，单位为 Bytes。

| d \ m | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| **1** | 0 | 4096 | 8192 | 12288 |
| **2** | 0 | 4096 | 8192 | 12288 |
| **3** | 0 | 4096 | 8192 | 12288 |

这个样例没有符合条件的 Dynamic Buffer，因此：

\[
D=0,\qquad M=4096B
\]

与前面推导的公式完全一致。

本次验证的是 Python 结构分析和增量计算逻辑，尚未在 A5 NPU 上验证实际编译峰值误差。

---

# 十二、对当前 UB 建模能力的评价

从后续模型开发的角度，我认为可以将现有能力总结为下表。

| 建模能力 | 当前状态 |
|---|---|
| PlanComputeBlock IR 解析 | 已实现 |
| SSA 依赖关系分析 | 已实现 |
| AIV 子块拆分 | 已实现 |
| UB 对齐 | 已实现 |
| DynamicCV Buffer 识别 | 已实现 |
| Ordinary Buffer 识别 | 已实现 |
| 固定 GM Load Buffer 识别 | 已实现 |
| Packed GM Load 识别 | 已实现 |
| d、m 参数化增量预测 | 已实现 |
| 基线编译校准 | 已实现 |
| UB 预算接入 autotune | 已实现 |
| 完整 Buffer 生命周期图 | 部分实现 |
| PlanMemory 地址复用模拟 | 部分实现，尚未接入主要预测路径 |
| d、m 非线性交互 | 保留接口，当前为 0 |
| Crosscore Buffer 数量建模 | 固定为 1 |
| GM Buffer 数量建模 | 固定为 1，另有固定 Load 规则 |
| Workspace Multibuffer 联合建模 | 尚未支持可变状态 |
| VF Merge Level 建模 | 固定为 0 |
| Preload 开关建模 | 固定关闭 |
| 跨 Tile Shape 统一预测 | 按配置族重新建立基线 |
| UB 配置直接映射性能收益 | 由 TTIR 模型承担，覆盖有限 |

我认为目前有三个最关键的技术问题。

### 1. Config 状态空间偏小

当前模型实际覆盖：

\[
(d,m)
\]

后续如果需要覆盖完整的 DynamicCV 和 Multibuffer 调优，可能需要扩展到：

\[
(d_{intra},d_{inter},d_{load},
m_{UB},m_{GM},m_{L1},m_{L0C})
\]

这些参数之间还会受到不同存储层级和编译优化策略的约束。

### 2. Buffer 数量变化与地址复用之间存在非线性关系

当前公式：

\[
U(d,m)=U_{11}+(d-1)D+(m-1)M
\]

在无复用或复用关系保持稳定时具有较好的可解释性。

当配置变化触发不同的 PlanMemory 复用策略时，还需要考虑：

\[
U(d,m)=U_{11}
+\Delta Dynamic
+\Delta Ordinary
+\Delta Interaction
+\Delta Reuse
\]

目前最后两项的建模仍然有限。

### 3. UB 容量模型与 TTIR 性能模型尚未完全联动

这是结合前面 TTIR 分析后，最值得关注的一点。

当前已经能预测：

```text
(d=1,m=1) 使用多少 UB
(d=2,m=2) 使用多少 UB
(d=3,m=4) 使用多少 UB
```

但普通 UB Multibuffer 的 m 变化，对应的性能收益仍然难以通过现有 TTIR 模型准确区分。

因此从整个 autotune 系统来看，最终需要解决的是一个带资源约束的优化问题：

\[
\boxed{
\begin{aligned}
\min_{\theta}\quad &T(\theta)\\
\text{s.t.}\quad &U_{UB}(\theta)\leq Budget_{UB}\\
&U_{L1}(\theta)\leq Capacity_{L1}\\
&U_{L0}(\theta)\leq Capacity_{L0}
\end{aligned}
}
\]

其中 \(\theta\) 包括 Tile Shape、各级 Buffer 深度以及调度策略。

**当前 UB 模型已经解决了其中一部分容量约束预测问题。下一步的核心价值在于建立 Buffer 数量、内存复用、流水重叠及执行时间之间的一致模型，使同一个 Config 的资源成本和性能收益能够被同时预测。**

> [分析流水线可配置参数与冲突](codex://threads/01a26e87-4713-7c10-99a6-f627dd937630) 你基于这里的分析，把这些编译选项加入到config的参数空间中，然后分析ub建模是否有遗漏的

<details><summary>3 previous messages</summary>

> 我会先读取你链接里的参数和冲突分析，再对照当前编译器和 autotune 入口扩展 Config 搜索空间，核查哪些组合能复用 UB 预测。
>
> 现有 `get_mixcv_configs`、`get_max_configs` 和 `hints` 共用一部分参数校验，但各自展开配置。我会让这三个入口都能识别新增选项，并处理 DynamicCV 与 Preload、Workspace，以及 `ub-aware-op` 与 VF Merge 的冲突。
>
> 我发现当前分支会把 `vf_merge_level` 当作废弃参数丢弃，`enable_lazy_loading` 也没有接到编译器。已补上这两条传参路径。接下来会补测链接中的 8 组流水策略和 7 组 VF 策略，并收紧 UB 模型的适用条件。
</details>

我已经基于你链接的[流水线可配置参数与冲突分析](codex://threads/01a26e87-4713-7c10-99a6-f627dd937630)，扩展了当前分支的 Config 搜索空间，并重新检查了 UB 模型的适用范围。

**主要结论是，当前 UB 模型只覆盖了完整编译参数空间中的一个很小的子空间。** 除了 Buffer 数量，还有流水线选择、VF Fusion、VF Merge、Preload、Buffer 生命周期及地址复用等因素会改变 UB 峰值。

本次已完成参数接入、冲突过滤和 UB 模型适用性检查，相关 **91 个测试全部通过**。新增参数的 UB 数学模型仍需进一步开发和实机校准。

# 一、扩展后的 Config 状态空间

我将参数空间划分为以下六类。

| 分类 | 参数 | 搜索取值示例 | UB 建模现状 |
|---|---|---|---|
| Tile | `BLOCK_M/N/K` | 32、64、128、256 | 按配置族建立基线 |
| 流水策略 | `enable_dynamic_cv_pipeline` | True / False | 仅支持 True |
| 流水策略 | `enable_preload` | True / False | 仅支持 False |
| 流水策略 | `enable_outer_main_loop` | True / False | 未建模 |
| 流水策略 | `enable_mixed_cv` | True / False | 未独立建模 |
| 流水策略 | `enable_lazy_loading` | True / False | 未建模 |
| 流水策略 | `disable_auto_inject_block_sync` | True / False | 未独立建模 |
| DynamicCV | `buf_slot_num_of_veccore` | 1、2、3 | ✅ 已建模 |
| DynamicCV | `buf_slot_num_of_crosscore` | 1、2 | 固定为 1 |
| DynamicCV | `buf_slot_num_of_gm` | 1、2、3 | 固定为 1 |
| Multibuffer | `multibuffer` | True / False | 仅支持 True |
| Multibuffer | `multibuffer_mode["ub"]` | 1、2、3、4 | ✅ 已建模 |
| Multibuffer | `multibuffer_mode["gm"]` | 1、2、4 | 固定为 1 |
| Multibuffer | `multibuffer_mode["l1"]` | 1、2 | 固定为 1 |
| Multibuffer | `multibuffer_mode["l0c"]` | 1、2 | 固定为 1 |
| Multibuffer | `set_workspace_multibuffer` | 0、2、4 | 固定为 0 |
| VF | `vf_fusion_mode` | max-parallel、all-op、ub-aware-op | 未独立建模 |
| VF | `vf_merge_level` | 0、1、2 | 仅支持 0 |
| VF | `enable_vf_stack_limit` | True / False | 未建模 |
| VF | `hfusion_enable_multiple_consumer_fusion` | True / False | 未建模 |
| VF | `enable_auto_vectorize_v2` | True / False | 未建模 |
| VF | `auto_vectorize_v2_max_fused_ops_num` | 正整数 | 未建模 |
| VF | `prevec_max_fused_ops_num` | 正整数 | 未建模 |
| 布局及内存 | `enable_flatten` | True / False | 未建模 |
| 布局及内存 | `enable_ubuf_saving` | True / False | 仅支持 False |
| TileMix | `tile_mix_cube_loop` | 2、4、8 | 间接反映在 IR |
| TileMix | `tile_mix_vector_loop` | 2、4、8 | 间接反映在 IR |

表中的数值是候选搜索示例，具体可执行范围还取决于编译器版本和目标硬件。

其中原有的部分参数已存在，本次重点补齐了流水策略、DynamicCV Buffer、VF 系列参数及其 Config 展开能力。

## 1.1 修改的代码

| 文件 | 修改内容 |
|---|---|
| [autotuner.py](./third_party/ascend/backend/runtime/autotuner.py:3114) | 扩展可搜索参数、取值校验、冲突过滤、候选去重 |
| [compiler.py](./third_party/ascend/backend/compiler.py:1054) | 增加 `enable_lazy_loading` 编译选项传递 |
| [utils.py](./third_party/ascend/backend/utils.py:179) | 恢复 `vf_merge_level` 的有效传递 |
| [costmodel_runtime.py](./third_party/ascend/backend/runtime/costmodel_runtime.py:276) | 补充 UB 模型适用范围检查 |
| [test_multibuffer_autotune.py](./third_party/ascend/unittest/pytest_ut/test_multibuffer_autotune.py) | 增加联合搜索空间及冲突回归测试 |
| [test_costmodel_runtime.py](./third_party/ascend/unittest/costmodel_ut/test_costmodel_runtime.py:80) | 增加 UB 模型配置兼容性测试 |

另外发现了两个原有的传参问题。

- `vf_merge_level` 虽然在 `NPUOptions` 和编译命令中存在，但此前被列入 `_DEPRECATED_NPU_OPTIONS`，用户传入的参数可能被清除。本次恢复了该参数。
- `enable_lazy_loading` 在 AscendNPU-IR 的编译选项中存在，当前 Triton 后端此前没有暴露对应入口。本次增加了该选项。

# 二、Config 参数之间的约束关系

完整的 Config 空间属于**带条件约束的离散搜索空间**。直接对所有参数执行笛卡尔积会产生大量重复、冲突或者实际不生效的配置。

## 2.1 流水线策略空间

```mermaid
flowchart TD
    A[Kernel Config] --> B{DynamicCV}

    B -->|开启| C[DynamicCV Pipeline]
    B -->|关闭| D{Workspace Multibuffer}

    C --> C1[Intra Buffer]
    C --> C2[Inter Buffer]
    C --> C3[GM Buffer]
    C --> C4[Outer Main Loop]

    D -->|0| E[无 CV 流水基线]
    D -->|2 或 4| F{Preload}

    F -->|开启| G[Preload / Skew]
    F -->|关闭| H[Unroll]

    G --> I[Lazy Loading]
    H --> I

    C --> J[VF 策略]
    E --> J
    I --> J

    J --> K[UB Multibuffer]
    K --> L[资源约束及性能评估]
```

结合前一个会话的分析，我将其归纳为四种主要的实验策略。

| 策略 | DynamicCV | Preload | Workspace MB | Intra/Inter |
|---|---|---|---|---|
| Baseline | False | False | 0 | — |
| Unroll | False | False | 2 / 4 | — |
| Preload | False | True | 2 / 4 | — |
| DynamicCV | True | False | 0 | 可变 |

这些是用来隔离不同流水策略的 Config 组合，实际后端是否真正应用相应优化，还需要结合编译结果判断。

## 2.2 VF 策略空间

根据链接中的分析，RegBase 路径下 `ub-aware-op` 会覆盖后续的 VF Merge 策略。

因此有效搜索空间按以下七种组合处理。

| 编号 | VF Fusion Mode | VF Merge Level |
|---|---|---:|
| V1 | max-parallel | 0 |
| V2 | max-parallel | 1 |
| V3 | max-parallel | 2 |
| V4 | all-op | 0 |
| V5 | all-op | 1 |
| V6 | all-op | 2 |
| V7 | ub-aware-op | 0 |

本次实现会将 `ub-aware-op` 对应的 Merge Level 归一化为 0，并对展开结果去重。

## 2.3 已实现的冲突处理

| 条件 | 搜索空间处理 |
|---|---|
| DynamicCV=True，Preload=True | 过滤，隔离两种流水实验 |
| DynamicCV=True，Workspace MB > 0 | 过滤 |
| DynamicCV=True，GM Multibuffer > 1 | 过滤 |
| DynamicCV=True，MixedCV=False | 过滤 |
| DynamicCV=False | 去除 DynamicCV 专属 Buffer 和 Outer Loop 参数 |
| Workspace MB=0，Preload=True，DynamicCV=False | 过滤 |
| DynamicCV 启用或后端 Workspace 关闭 | 去除 Lazy Loading 搜索维度 |
| `ub-aware-op` | Merge Level 归一为 0 |
| AutoVectorize V2=False | 去除对应最大融合数量参数 |
| `num_stages` 与 `multibuffer_mode` 同时指定 | 保留原有冲突报错 |

这些规则用于自动展开 Config 的路径。显式手写的独立 Config 仍然需要遵循编译器自身的参数语义。

原来的默认搜索入口也保留了已有的 8 个默认候选，新增维度按需开启，避免默认搜索空间爆炸。

## 2.4 扩展后如何使用

例如可以直接构造以下配置矩阵。

```python
from triton.backends.ascend.runtime.autotuner import (
    get_autotune_cv_config,
)

configs = get_autotune_cv_config(
    enable_dynamic_cv_pipeline=[False, True],
    enable_preload=[False, True],
    set_workspace_multibuffer=[0, 2, 4],

    buf_slot_num_of_veccore=[2, 3],
    buf_slot_num_of_crosscore=[1, 2],
    buf_slot_num_of_gm=[1],

    vf_fusion_mode=[
        "max-parallel",
        "all-op",
        "ub-aware-op",
    ],
    vf_merge_level=[0, 1, 2],
)
```

这个例子的原始笛卡尔积大小为：

\[
2\times2\times3\times2\times2\times1\times3\times3
=432
\]

经过冲突处理和去重后：

| 流水策略 | 状态数 |
|---|---:|
| Baseline | 1 |
| Unroll | 2 |
| Preload | 2 |
| DynamicCV | 4 |
| 合计 | 9 |

叠加 7 种 VF 策略：

\[
\boxed{9\times7=63}
\]

这个 **432 → 63** 的配置展开结果已经通过本地回归测试。

如果再叠加普通 UB Multibuffer 的四种取值，在其他参数保持独立且有效的条件下，每种 Tile 可以形成 252 个候选。

---

# 三、重新审视当前 UB 模型

## 3.1 当前 UB 模型的数学表达

前面分析得到当前实现为：

\[
\boxed{
U(d,m)=U_{11}+(d-1)D+(m-1)M
}
\]

其中：

- \(U_{11}\)：真实编译器获得的基线 UB 峰值。
- \(D\)：DynamicCV 核内可变 Buffer 的单份总大小。
- \(M\)：普通 UB Multibuffer 可变 Buffer 的单份总大小。
- \(d\)：Vector 核内 Buffer 数量。
- \(m\)：普通 UB Multibuffer 数量。

模型只覆盖：

\[
d\in\{1,2,3\},\qquad m\in\{1,2,3,4\}
\]

其余编译条件在同一配置族内固定。

## 3.2 扩展 Config 后的真实建模需求

现在一个完整配置可以表达为：

\[
\theta=(T,P,D,M,F,L)
\]

| 符号 | 参数集合 |
|---|---|
| \(T\) | Tile Shape |
| \(P\) | Pipeline 策略 |
| \(D\) | DynamicCV 各类 Buffer 深度 |
| \(M\) | 各级 Multibuffer |
| \(F\) | VF Fusion、Merge 及其约束 |
| \(L\) | Layout、内存优化、地址复用策略 |

UB 使用量应该由这些参数共同决定。

```mermaid
flowchart LR
    T[Tile Shape] --> A[Tensor Shape]
    P[Pipeline 策略] --> B[Buffer 创建与传递]
    D[DynamicCV 深度] --> C[Buffer 副本数]
    M[Multibuffer] --> C
    F[VF Fusion / Merge] --> E[中间 Tensor 消除及融合]
    L[Layout / Alignment] --> H[物理 Buffer 大小]

    A --> H
    B --> I[Buffer 集合]
    C --> I
    E --> I
    H --> I

    I --> J[生命周期分析]
    J --> K[地址复用及内存规划]
    K --> U[UB Peak]
```

当前模型主要处理了其中的物理 Buffer 大小和部分 Buffer 副本数量。

# 四、UB 建模具体遗漏了哪些内容

## 4.1 遗漏一：VF Fusion 和 VF Merge 对 UB 的影响

**优先级最高。**

这部分对于 A5 的 RegBase 架构尤其重要。

假设有如下计算：

```python
a = tl.load(x)
b = tl.exp(a)
c = b * scale
d = c + bias
tl.store(y, d)
```

### 未充分融合

```text
Load
  ↓
UB Buffer A
  ↓
Exp
  ↓
UB Buffer B
  ↓
Mul
  ↓
UB Buffer C
  ↓
Add
  ↓
UB Buffer D
```

### VF 融合后的一种可能结果

```text
Load
  ↓
UB Input
  ↓
VF {
    Exp
    Mul
    Add
}
  ↓
UB Output
```

部分中间结果可以在寄存器中传递，减少必须物化到 UB 的 Buffer。

但是融合也可能增加寄存器压力、栈空间和额外临时存储。

因此 VF 相关参数会影响：

| 参数 | 可能影响 UB 的方式 |
|---|---|
| `vf_fusion_mode` | 改变需要物化的中间 Tensor |
| `vf_merge_level` | 改变 VF 边界和中间 Buffer |
| `enable_vf_stack_limit` | 改变融合限制及临时空间需求 |
| `hfusion_enable_multiple_consumer_fusion` | 改变多消费者 Tensor 的物化和复用 |
| `auto_vectorize_v2_max_fused_ops_num` | 改变融合区域大小 |
| `prevec_max_fused_ops_num` | 改变前期融合边界 |

目前 UB 模型在 `vf_merge_level=0` 的条件下工作，无法直接推导上述变化。

未来可以增加：

\[
\Delta U_{VF}
=
U_{materialized}
+U_{temporary}
+U_{spill}
-U_{eliminated}
\]

这里各项需要从融合后的 IR 或编译器分析结果中获取，具体 spill 是否落在 UB 也需要按实际后端确认。

---

## 4.2 遗漏二：DynamicCV 跨核 Buffer 深度

当前模型只将：

```python
buf_slot_num_of_veccore
```

作为可变参数。

另外两个参数：

```python
buf_slot_num_of_crosscore
buf_slot_num_of_gm
```

都固定为 1。

但是实际 DynamicCV 数据交接可能包含：

```mermaid
flowchart LR
    A[Cube] --> B[跨核 Workspace]
    B --> C[Vector Load]
    C --> D[UB Buffer]
    D --> E[Vector Compute]
    E --> F[核内 UB Buffer]
    F --> G[Vector Compute]
```

跨核 Buffer 深度可能同时影响：

- GM Workspace 版本数量。
- Vector 侧接收 Buffer。
- 数据交接的生命周期。
- 生产者与消费者之间的等待。
- 本地 Buffer 的复用机会。

其中跨核 Workspace 自身属于 GM 资源，不能直接将整个 Workspace 大小计入 UB。

未来 DynamicCV 模型可以拆为：

\[
\Delta U_{Dynamic}=
\Delta U_{intra}
+\Delta U_{inter-local}
+\Delta U_{load-local}
+\Delta U_{interaction}
\]

特别需要注意 `buf_slot_num_of_gm`。根据链接中的分析，相关属性可以传入，但对应的 DecoupleComputeAndMemory 变换是否在当前主流水实际执行仍需验证。

因此这一维度可以参与配置实验，暂时不能假设它必然产生对应倍数的 UB 增量。

---

## 4.3 遗漏三：后端 Preload 与 Unroll 流水

当前 UB 模型依赖 DynamicCV 执行时产生的 PlanComputeBlock IR。

当：

```python
enable_dynamic_cv_pipeline = False
```

进入后端 CV Pipeline 时，当前模型失去了原有分析入口。

这意味着以下三类状态目前都缺少专用 UB 预测：

| 流水策略 | 当前 UB 增量模型 |
|---|---|
| 无流水基线 | 无 |
| Unroll CV Pipeline | 无 |
| Preload / Skew | 无 |

### Preload 为什么影响 UB

以下面一个简化的例子说明。

```text
普通执行

Load0 → Compute0 → Store0
                         Load1 → Compute1 → Store1
```

开启提前加载：

```text
Preload

Load0 → Compute0 → Store0
          Load1 → Compute1 → Store1
```

在 Compute0 仍使用原有输入时，Load1 已经将下一轮数据搬入本地存储。

此时可能增加：

- 下一轮输入 Buffer。
- 当前输出与下一轮输入的生命周期重叠。
- 循环展开产生的临时 Buffer。
- 地址复用冲突。

这部分需要根据流水变换后的生命周期计算峰值。

## 4.4 遗漏四：Lazy Loading

本次已经增加了 `enable_lazy_loading` 参数接入。

该选项与 NPU-IR 的 CV Pipelining 工作集构建有关。

源码参考：

- [Options.td:600](./third_party/ascend/AscendNPU-IR/bishengir/include/bishengir/Tools/bishengir-compile/Options.td:600)
- [WorklistBuilder.cpp:766](./third_party/ascend/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Utils/WorklistBuilder.cpp:766)

Lazy Loading 可能改变 Load 操作的归属、复制方式及发生位置。

例如：

```text
提前加载

Buffer A  [========================]
Buffer B       [===================]
Buffer C            [==============]
```

通过重新安排 Load，可能形成：

```text
延迟加载

Buffer A  [========]
Buffer B           [========]
Buffer C                    [======]
```

两者 Tensor 大小相同，但峰值占用可能不同。

当前线性模型只根据 Buffer 大小和数量计算增量，无法表达这种差异。

---

## 4.5 遗漏五：不同存储层级的 Multibuffer 联动

当前模型已经支持：

```python
multibuffer_mode = {
    "ub": m,
    "gm": 1,
    "l1": 1,
    "l0c": 1,
}
```

但真正的搜索空间可能包含：

```python
multibuffer_mode = {
    "ub": 3,
    "gm": 2,
    "l1": 2,
    "l0c": 2,
}
```

这时需要同时考虑多个独立的资源约束。

| 存储层级 | 主要用途 | 对 UB 的影响 |
|---|---|---|
| GM | 跨核 Workspace | 间接 |
| L1 | Cube 输入缓存 | 间接 |
| L0A/L0B | Cube 计算输入 | 间接 |
| L0C | Cube 累加结果 | 可能改变跨核交接 |
| UB | Vector 输入、中间结果、输出 | 直接 |

更合理的扩展方向是建立多资源容量模型。

\[
\mathbf U(\theta)=
\begin{bmatrix}
U_{UB}(\theta)\\
U_{L1}(\theta)\\
U_{L0A}(\theta)\\
U_{L0B}(\theta)\\
U_{L0C}(\theta)\\
U_{Workspace}(\theta)
\end{bmatrix}
\]

每个资源独立评估容量，并通过调度关系建立关联。

---

## 4.6 遗漏六：Buffer 生命周期及地址复用

这是当前 UB 数学模型最根本的限制。

目前公式为：

\[
U(d,m)=U_{11}+(d-1)D+(m-1)M
\]

它隐含了一个假设，新增 Buffer 对 UB 的边际成本在不同配置中保持稳定。

但实际发生地址复用时，这个假设可能不成立。

例如：

| Buffer | 大小 | 生命周期 |
|---|---:|---|
| A | 64 KiB | 0～5 |
| B | 32 KiB | 2～8 |
| C | 64 KiB | 6～10 |

```text
时间       0 1 2 3 4 5 6 7 8 9 10

A          ███████████
B              █████████████
C                      ██████████
```

无复用总需求：

\[
64+32+64=160\ KiB
\]

A 和 C 可以复用地址时，峰值可能只有：

\[
64+32=96\ KiB
\]

如果增大 Buffer 深度，A 的生命周期延长，与 C 发生重叠，那么峰值可能出现非连续增长。

当前仓库已有 [memory_planner.py](./third_party/ascend/costmodel/ub/memory_planner.py:130)，实现了部分冲突检测、存活下界计算、地址放置策略。

但是 [build_parametric_model.py](./third_party/ascend/costmodel/ub/stages/build_parametric_model.py:59) 仍明确设置：

```python
projected_entry_graph_complete=False
```

因此地址复用尚未进入可信的完整预测路径。

---

## 4.7 遗漏七：编译器回退和自动重试

这里还有一个容易被忽略的问题。

用户请求的 Config 和实际生效的 Config 可能存在差异。

```mermaid
flowchart TD
    A[Requested Config] --> B[编译器优化]
    B --> C{DynamicCV 成功}
    C -->|是| D[DynamicCV 实际配置]
    C -->|否| E[恢复后端流水配置]

    D --> F{资源是否满足}
    E --> F

    F -->|是| G[最终编译配置]
    F -->|否| H[调整 VF 或 Multibuffer 后重试]
    H --> G

    G --> I[实际 UB 峰值]
```

如果模型始终使用请求参数，那么出现以下情况时预测就可能失真：

- DynamicCV 实际回退。
- 编译器降低 Buffer 数量。
- 编译器调整 VF 合并策略。
- 流水优化未匹配当前算子结构。

因此后续建模需要区分：

\[
\theta_{requested}
\]

和：

\[
\theta_{effective}
\]

并记录编译器真实采用的优化结果。

---

# 五、当前 UB 模型遗漏程度汇总

| 建模项 | 当前状态 | 优先级 | 建议方案 |
|---|---|---|---|
| DynamicCV 核内 Buffer | 已实现 | — | 继续验证 |
| 普通 UB Multibuffer | 已实现 | — | 继续验证 |
| Packed GM Load | 已实现 | — | 补充覆盖 |
| VF Fusion | 缺失 | P0 | 融合后 Buffer 物化分析 |
| VF Merge | 缺失 | P0 | 分析合并前后 Buffer 差异 |
| Buffer 生命周期 | 部分实现 | P0 | 完整生命周期图 |
| PlanMemory 地址复用 | 部分实现 | P0 | 对齐编译器内存规划 |
| DynamicCV 回退 | 缺失 | P0 | 记录实际生效配置 |
| Crosscore Buffer | 缺失 | P1 | 区分 GM 和本地接收 Buffer |
| Preload | 缺失 | P1 | 展开循环及生命周期分析 |
| Unroll Pipeline | 缺失 | P1 | 建立后端流水 IR 输入 |
| Lazy Loading | 缺失 | P1 | Load 生命周期变化分析 |
| UB Saving | 缺失 | P1 | Inplace 和复用变换分析 |
| TileMix | 部分覆盖 | P1 | 分段后的 Buffer Geometry |
| GM Buffer Depth | 待确认实际生效 | P2 | 先验证 Pass |
| L1/L0C 联动 | 缺失 | P2 | 多层级资源模型 |
| VF Stack / Spill | 缺失 | P2 | 获取实际寄存器及临时空间信息 |

# 六、建议的 UB 模型扩展架构

结合现有代码，我倾向于保留当前的基线增量模型，在其基础上增加一个更完整的 Buffer 图分析层。

```mermaid
flowchart TD
    A[Config] --> B[配置解析与冲突消除]
    B --> C[Effective Config]

    C --> D{Pipeline Strategy}

    D --> E[DynamicCV IR]
    D --> F[Backend Preload IR]
    D --> G[Backend Unroll IR]
    D --> H[Baseline IR]

    E & F & G & H --> I[统一 Buffer Graph]

    I --> J[Buffer Family Analysis]
    I --> K[VF Fusion Analysis]
    I --> L[Physical Geometry]
    I --> M[Lifetime Analysis]

    J & K & L & M --> N[参数化 Memory Entry]

    N --> O[Memory Planner]
    O --> P[UB Peak]
    O --> Q[L1 / L0C Peak]
    O --> R[Workspace Size]

    P & Q & R --> S[资源可行性判断]
    S --> T[TTIR 调度性能模型]
    T --> U[Top-K 实测]
```

其中最重要的统一数据结构可以抽象成：

```python
@dataclass
class BufferEntry:
    origin: str
    memory_scope: str

    logical_shape: tuple
    physical_shape: tuple
    dtype: str
    aligned_bytes: int

    producer_block: int
    consumer_blocks: tuple

    lifetime_start: int
    lifetime_end: int

    multiplicity_kind: str
    multiplicity: int

    alias_group: int
    fusion_group: int
```

每个 Buffer 都具备三个基本属性：

1. **单份物理大小**，由 Shape、dtype、AIV 拆分、布局与对齐决定。
2. **副本数量**，由 DynamicCV、Multibuffer、Preload 等策略决定。
3. **生命周期及地址复用关系**，由调度、融合及内存规划决定。

通过这三个属性统一描述 UB 占用。

## 6.1 更完整的数学模型

首先计算无复用的内存需求：

\[
U_{sum}(\theta)=
\sum_{b\in Buffers(\theta)}
Size_b(\theta)\times Count_b(\theta)
\]

然后计算同时存活的内存下界：

\[
U_{live}(\theta)=
\max_t\sum_{b\in Live(t,\theta)}
Size_b(\theta)
\]

最后通过地址规划器预测实际分配峰值：

\[
\boxed{
U_{peak}(\theta)=
\max_b\left(Offset_b+Size_b\right)
}
\]

地址分配需要满足：

- 同时存活的独立 Buffer 地址不冲突。
- 满足硬件对齐规则。
- 满足 Buffer 副本和复用约束。
- 满足 Inplace 和 Alias 规则。

这样可以同时表达 VF Fusion 的 Buffer 消除、Multibuffer 的副本增加、Preload 的生命周期变化及地址复用。

---

# 七、本次修改的验证结果

已运行以下四组测试：

- `test_multibuffer_autotune.py`
- `test_costmodel_runtime.py`
- `test_ub_model.py`
- `test_npu_compare.py`

结果：

```text
91 passed, 2 warnings
git diff --check passed
```

新增测试覆盖：

- 432 个原始组合过滤为 63 个有效实验配置。
- DynamicCV 与普通 UB Multibuffer 的 12 个状态。
- VF Fusion 与 Merge Level 的组合去重。
- DynamicCV 与 Preload 冲突。
- Lazy Loading 参数展开。
- 超出当前 UB 模型适用范围的配置回退。

当前本机缺少 `bishengir-compile` 和 Ascend NPU 环境，因此还没有验证新增选项在实际编译产物中的生效情况，以及各配置的真实 UB 峰值。代码已修改到工作区，尚未提交。

**我认为下一阶段最应该优先做的是 VF Fusion / VF Merge 与 Buffer 生命周期建模。** 这两部分会直接改变当前公式中的 \(D\)、\(M\) 和基线复用关系。先解决这两部分，才能更可靠地将现有 12 状态的 UB 模型扩展到完整的流水和融合搜索空间。

> 我需要换设备继续做当前聊天的工程，因为有git远程仓库，我想把当前的修改提交到远程仓库后在新设备上继续当前会话的讨论以及做修改，你告诉我应该怎么做

<details><summary>1 previous message</summary>

> 我先核对当前分支、远端和未提交文件，再给你一套换机步骤，确保代码和讨论上下文都能接上。
</details>

建议你采用 **Git 独立开发分支 + 项目交接文档 + Codex 会话上下文迁移** 的方式。这样换设备后，既能延续代码开发，也能保留我们前面讨论的建模思路和研究结论。

我已经检查了当前仓库状态，有几个地方需要特别注意。

# 一、当前项目状态

### Git 远程仓库

| Remote | 仓库 | 用途 |
|---|---|---|
| `origin` | [kcanamgal/triton-ascend](https://github.com/kcanamgal/triton-ascend) | 你的个人仓库，建议推送到这里 |
| `upstream` | [triton-lang/triton-ascend](https://github.com/triton-lang/triton-ascend) | 官方仓库 |
| `wyz` | [wangyuzhong12/triton-ascend](https://github.com/wangyuzhong12/triton-ascend) | 当前 UB Cost Model 的来源 |

当前工作区：

```text
HEAD detached at wyz/ub_cost
Commit: 9ef052298
```

**你目前处于 detached HEAD 状态，需要先创建本地开发分支。**

### 当前未提交的修改

| 文件 | 内容 | 建议提交 |
|---|---|---|
| `backend/compiler.py` | Lazy Loading 参数接入 | ✅ |
| `backend/runtime/autotuner.py` | Config 搜索空间扩展 | ✅ |
| `backend/runtime/costmodel_runtime.py` | UB 模型适用范围 | ✅ |
| `backend/utils.py` | VF Merge 参数恢复 | ✅ |
| `test_costmodel_runtime.py` | UB 模型测试 | ✅ |
| `test_multibuffer_autotune.py` | 参数空间测试 | ✅ |
| `AGENTS.md` | Codex 项目开发规范 | ✅ |
| `AscendNPU-IR` | 子模块版本变化 | 单独处理 |
| `build_project.sh` | 本地构建脚本 | 检查后决定 |
| `.opencode/` | 本地工具配置 | 暂不提交 |

# 二、在当前设备上提交代码

## 第一步：创建开发分支

在当前项目目录执行：

```bash
git switch -c codex/ub-costmodel-dev
```

这样就会基于当前的 `wyz/ub_cost` 创建独立开发分支，并保留所有工作区修改。

## 第二步：添加相关修改

建议精确添加文件，避免将本地工具配置一并提交。

```bash
git add AGENTS.md

git add third_party/ascend/backend/compiler.py
git add third_party/ascend/backend/runtime/autotuner.py
git add third_party/ascend/backend/runtime/costmodel_runtime.py
git add third_party/ascend/backend/utils.py

git add third_party/ascend/unittest/costmodel_ut/test_costmodel_runtime.py
git add third_party/ascend/unittest/pytest_ut/test_multibuffer_autotune.py
```

检查：

```bash
git diff --cached --stat
git diff --cached --check
```

## 第三步：提交

```bash
git commit -s -m "[CostModel](feat) Expand Ascend pipeline autotune search space and UB model compatibility checks"
```

## 第四步：推送至个人远程仓库

```bash
git push -u origin codex/ub-costmodel-dev
```

推送后，新分支地址将是：

[github.com/kcanamgal/triton-ascend/tree/codex/ub-costmodel-dev](https://github.com/kcanamgal/triton-ascend/tree/codex/ub-costmodel-dev)

---

# 三、AscendNPU-IR 子模块需要特别处理

我检查到当前主仓库记录的子模块版本与实际检出的版本不同。

| 项目 | Commit |
|---|---|
| 主仓库记录版本 | `4dae2d0b0` |
| 当前实际使用版本 | `bb13ef612` |

当前子模块内部没有未提交文件，实际版本属于其远端 `origin/master`。

由于此前流水线参数和冲突分析涉及 AscendNPU-IR 的源码，建议在新设备上复现当前的 `bb13ef612` 版本。

如果你希望将当前子模块版本也固定到开发分支中，可以单独提交：

```bash
git add third_party/ascend/AscendNPU-IR

git commit -s -m "[Build](chore) Pin AscendNPU-IR revision for pipeline cost model development"

git push
```

这样在新设备上初始化子模块，就可以获取对应版本。

这个子模块版本变化在我们本次代码修改之前就已经存在，其与当前主仓库的完整编译兼容性还没有经过验证。

---

# 四、如何迁移当前 Codex 聊天上下文

这是换设备时最值得提前准备的部分。

**Git 能够同步代码和项目文档，当前聊天记录、推理过程及本地工具执行历史不会随 Git 自动迁移。**

建议在项目中增加一套专门用于连续开发的上下文文档。

```text
triton-ascend/
├── AGENTS.md
│
└── docs/
    └── costmodel/
        ├── PROJECT_CONTEXT.md
        ├── TTIR_MODEL.md
        ├── UB_MODEL.md
        ├── CONFIG_SPACE.md
        ├── PIPELINE_CONFLICTS.md
        └── ROADMAP.md
```

各文档分别记录以下内容。

| 文档 | 内容 |
|---|---|
| `AGENTS.md` | 仓库开发规范、测试要求、上下文阅读入口 |
| `PROJECT_CONTEXT.md` | 项目背景、分支来源、研究目标、当前进度 |
| `TTIR_MODEL.md` | TTIR 模型架构、算子公式、流水调度、DynamicCV DAG |
| `UB_MODEL.md` | Buffer Family、增量公式、生命周期及地址复用 |
| `CONFIG_SPACE.md` | 完整 Config 参数空间、取值范围、组合规则 |
| `PIPELINE_CONFLICTS.md` | DynamicCV、Preload、Unroll、VF 等冲突关系 |
| `ROADMAP.md` | 当前建模遗漏、待开发功能、实验方案和优先级 |

尤其建议保留我们已经形成的这些结论：

- TTIR 与 UB 两套模型的关系。
- TileMix、Workspace Multibuffer、DynamicCV 的具体数学模型。
- 当前 UB 模型的二维线性公式。
- 12 个 UB 状态的生成逻辑。
- 新增 Config 参数及冲突过滤规则。
- 432 个原始组合归约为 63 个实验组合的具体过程。
- VF Fusion、Preload、跨核 Buffer 和地址复用的建模缺口。
- 已完成的 91 个测试及尚未完成的 NPU 验证。
- 当前主仓库及子模块 Commit。
- 前面两个 Codex 会话的研究结论。

这样即使新设备无法直接打开原有聊天记录，新会话也可以从仓库中恢复工程上下文。

---

# 五、在新设备上恢复工程

如果新设备还没有这个仓库，执行：

```bash
git clone \
    --branch codex/ub-costmodel-dev \
    --recurse-submodules \
    git@github.com:kcanamgal/triton-ascend.git
```

进入项目：

```bash
cd triton-ascend
```

重新添加其他远程仓库：

```bash
git remote add upstream \
    git@github.com:triton-lang/triton-ascend.git

git remote add wyz \
    git@github.com:wangyuzhong12/triton-ascend.git
```

同步远程分支：

```bash
git fetch --all
```

检查环境：

```bash
git status
git branch -vv
git remote -v
git submodule status
```

如果没有在主仓库提交子模块版本变化，还需要单独恢复此前使用的版本：

```bash
git -C third_party/ascend/AscendNPU-IR fetch origin master

git -C third_party/ascend/AscendNPU-IR checkout bb13ef612
```

如果新设备已经有这个项目，只需要：

```bash
git fetch origin

git switch --track origin/codex/ub-costmodel-dev

git submodule update --init --recursive
```

# 六、在新设备上继续 Codex 会话

登录相同的 ChatGPT/Codex 账号，打开新设备上的项目目录。如果历史会话可用，可以尝试直接进入原会话并确认工作目录已经切换到新设备。

如果需要新建会话，准备好上述交接文档后，可以直接发送以下提示词。

```text
请继续这个仓库的 Ascend Cost Model 开发工作。

当前开发分支为 codex/ub-costmodel-dev，
基于 wyz/ub_cost 的 9ef052298 开发。

首先阅读：

1. AGENTS.md
2. docs/costmodel/PROJECT_CONTEXT.md
3. docs/costmodel/TTIR_MODEL.md
4. docs/costmodel/UB_MODEL.md
5. docs/costmodel/CONFIG_SPACE.md
6. docs/costmodel/PIPELINE_CONFLICTS.md
7. docs/costmodel/ROADMAP.md

此前已经完成：

- TTIR 性能模型架构及数学公式分析
- DynamicCV Segment DAG 建模分析
- UB Buffer Family 和增量模型分析
- 流水线编译参数与冲突分析
- Config 搜索空间扩展
- UB 模型适用范围检查
- 91 个本地测试

当前研究目标是建立面向 Ascend A5 的编译配置
性能与资源联合预测模型，支持自动调优。

下一阶段重点研究：

1. VF Fusion 和 VF Merge 对 UB 的影响。
2. Buffer 生命周期与 PlanMemory 地址复用。
3. DynamicCV 跨核 Buffer 建模。
4. Preload、Unroll 和 Lazy Loading 建模。
5. UB 容量模型和 TTIR 性能模型的联合优化。

先检查当前代码和文档的一致性，再延续此前的工作。
使用中文与我交流。
```

---

# 七、我建议你采用的迁移方式

```mermaid
flowchart LR
    subgraph A[当前设备]
        A1[当前代码修改]
        A2[Codex 聊天研究结论]
        A3[AGENTS.md]
        A4[工程交接文档]

        A2 --> A4
    end

    subgraph B[GitHub]
        B1[codex/ub-costmodel-dev]
    end

    subgraph C[新设备]
        C1[Clone 仓库]
        C2[读取工程上下文]
        C3[继续 Codex 开发]
    end

    A1 --> B1
    A3 --> B1
    A4 --> B1

    B1 --> C1
    C1 --> C2
    C2 --> C3
```

我建议先在当前设备把工程上下文文档整理完成，再将代码和文档一起推送。

这样后续无论是换设备、换会话、换模型，还是将项目交给其他开发者，都可以从同一份仓库恢复开发进度。

**当前我只检查了仓库状态，还没有执行 commit、push 或创建上述交接文档。** 你可以直接告诉我「帮我完成工程交接文档并提交推送到 origin」，我就可以把整个迁移准备过程一起完成。
