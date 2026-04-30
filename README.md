# scAgent

`scAgent` 是一个面向单细胞 RNA-seq 分析的自主智能体项目。它基于 LangGraph 的 ReAct 循环组织推理与工具调用，结合 scverse 生态中的常用分析库，目标是在尽量少人工干预的前提下，自动完成从原始计数数据到下游生物学解释的整套分析流程。

项目的核心思想不是把流程硬编码成一条固定脚本，而是把单细胞分析拆成多个可调用工具，再由大模型根据当前数据状态、分析结果和预设规则，动态决定下一步应该做什么、选哪些参数、是否需要人工确认。

## 项目目标

这个项目主要解决以下问题：

- 给定一个单细胞数据文件，自动完成标准 scRNA-seq 分析流程
- 让大模型像分析人员一样逐步判断，而不是死板执行固定 pipeline
- 在关键步骤加入人工审核，降低误删细胞等高风险操作带来的问题
- 支持中断恢复，避免长流程分析因为中途退出而全部重跑
- 让整个分析过程可追踪、可复用、可扩展

## 主要功能

当前项目覆盖了单细胞分析中的主要环节：

- 数据加载：支持 `.h5ad`、10x `mtx`、10x `h5`，也支持多样本目录拼接
- 数据巡检：自动查看 `obs`、`var`、`obsm`、`uns`，并尝试识别 batch 和 perturbation 信息
- 质量控制：计算基因数、UMI 数、线粒体比例等指标
- 细胞过滤：基于 MAD 阈值过滤低质量细胞和低表达基因
- 双细胞检测：使用 Scrublet 进行 doublet detection 与移除
- 归一化：支持 `shifted_log` 和 `pearson_residuals`
- 高变基因选择：支持 `seurat_v3`、`cell_ranger`
- 降维：PCA、UMAP
- 批次整合：Harmony、scVI、Scanorama、BBKNN
- 聚类：Leiden 聚类与多分辨率评估
- 细胞注释：CellTypist 自动注释和 marker 验证
- 差异分析：rank genes 与 pseudobulk DE
- 通路与转录因子活性分析：PROGENy、DoRothEA
- 扰动分析：Augur、Mixscape
- 结果导出：最终 `h5ad`、obs 元数据、summary JSON、图表和表格

## 分析流程概览

默认分析顺序大致如下：

1. 加载数据并检查基本结构
2. 计算 QC 指标
3. 进行细胞/基因过滤
4. 检测并移除双细胞
5. 对数据做归一化
6. 选择高变基因
7. 运行 PCA
8. 如存在批次效应，执行 batch integration
9. 计算邻接图与 UMAP
10. 进行 Leiden 聚类，并评估不同分辨率
11. 用 CellTypist 做细胞类型注释
12. 做差异表达分析
13. 做通路与 TF 活性分析
14. 如存在扰动信息，继续做扰动响应分析
15. 导出最终结果

其中 `filter_cells` 和 `remove_doublets` 默认带有人在回路中的审核机制。

## 核心特点

### 1. 自主决策

项目并不是写死每一步参数，而是由 LLM 结合当前数据状态决定：

- 当前是否已经完成上一步
- 数据是否包含 batch 信息
- 是否存在 perturbation 信息
- 哪种 integration 方法更合适
- 是否需要从错误中恢复并尝试替代方案

### 2. HITL 人工审核

对于会真正删除细胞的关键步骤，项目默认会暂停并等待人工确认：

- `filter_cells`
- `remove_doublets`

这样可以避免代理在阈值选择不合适时直接破坏数据。若你想完全自动化运行，可以加 `--no-hitl`。

### 3. 断点恢复

项目使用 LangGraph + SQLite checkpointer 保存运行状态。分析中断后，可以通过 `thread_id` 从上次位置继续运行，而不是从头再来。

### 4. 以文件路径传递 AnnData

项目没有把 AnnData 对象直接放进 agent state，而是只在状态中保存 `adata_path`。每个工具自己读取 `.h5ad`、处理、写回。这样设计的优点是：

- LangGraph 状态可序列化
- 支持 checkpoint / resume
- 中间结果落盘，可追踪、可复查
- 降低内存态对象在长流程中的管理复杂度

## 项目结构

```text
scAgent/
├── configs/
│   └── default.yaml              # 默认配置
├── notebooks/
│   └── demo_walkthrough.ipynb    # 演示 notebook
├── src/
│   └── scagent/
│       ├── __init__.py
│       ├── agent.py              # LLM 初始化与 agent reasoning 节点
│       ├── cli.py                # CLI 入口：run / resume
│       ├── config.py             # Pydantic 配置模型与 YAML 加载
│       ├── graph.py              # LangGraph 状态机构建与编译
│       ├── hitl.py               # 人工审核逻辑
│       ├── prompts.py            # 系统提示词模板
│       ├── state.py              # LangGraph state 定义
│       ├── utils.py              # 工具函数
│       └── tools/                # 各类分析工具
│           ├── __init__.py
│           ├── io_tools.py
│           ├── inspect_tools.py
│           ├── qc_tools.py
│           ├── normalization_tools.py
│           ├── feature_tools.py
│           ├── dimred_tools.py
│           ├── integration_tools.py
│           ├── clustering_tools.py
│           ├── annotation_tools.py
│           ├── de_tools.py
│           ├── pathway_tools.py
│           └── perturbation_tools.py
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_graph.py
    ├── test_hitl.py
    ├── test_utils.py
    └── test_tools/
```

## 技术栈

### Agent / 编排层

- `LangGraph`：负责状态机、循环执行、checkpoint、interrupt/resume
- `LangChain Core`：消息结构、工具绑定
- `langgraph-checkpoint-sqlite`：SQLite 持久化

### 大模型接入

项目支持多种 provider：

- `anthropic`
- `openai`
- `minimax`
- `openai_compatible`

当前默认配置已经改为 MiniMax。

### 单细胞分析生态

- `scanpy`
- `anndata`
- `scvi-tools`
- `celltypist`
- `decoupler`
- `pertpy`
- `scrublet`
- `pydeseq2`

### 工程基础设施

- `Pydantic`：配置建模与校验
- `PyYAML`：配置文件加载
- `Typer`：命令行接口
- `Rich`：终端输出美化
- `structlog`：结构化日志

## 工作原理

### 1. 状态定义

项目使用 `CytoSeqState` 这个 LangGraph state 保存运行上下文，里面主要包含：

- `messages`：对话消息历史
- `adata_path`：当前 h5ad 路径
- `output_dir`：输出目录
- `current_step`：当前分析步骤
- `completed_steps`：已完成步骤列表
- `pipeline_metrics`：流程指标
- `config`：当前配置
- `has_batch`：是否检测到批次信息
- `has_perturbation`：是否检测到扰动信息
- `last_error`：最近一次错误

### 2. Agent 节点

`agent.py` 中的 agent node 会把：

- 系统提示词
- 当前状态
- 历史消息

一起发给 LLM，然后让模型决定：

- 现在该调用哪个工具
- 传什么参数
- 是否需要改用替代策略

### 3. 工具执行

每个工具基本遵循统一模式：

1. 从 `adata_path` 读取 h5ad
2. 调用对应分析库处理数据
3. 把结果写回同一个 h5ad
4. 返回文本摘要给 agent

如果执行失败，工具会返回：

```text
ERROR: ...
```

这样 agent 可以把错误作为上下文继续推理，而不是整个流程直接崩掉。

### 4. 路由逻辑

整体控制流可以简化理解为：

```text
用户输入 -> agent_reason -> 判断是否调工具
                        -> tools -> 更新状态 -> 回到 agent_reason
                        -> hitl_review -> 审核通过/拒绝/修改
                        -> END
```

其中：

- 没有工具调用时，流程结束
- 命中 HITL 工具时，先进入人工审核节点
- 工具执行完成后，状态机会更新当前 step 和已完成步骤

## 已实现工具一览

### I/O 工具

- `load_data`
- `save_checkpoint`
- `export_results`

### 检查与可视化

- `describe_adata`
- `compute_qc_statistics`
- `plot_qc_metrics`

### 质量控制

- `calculate_qc_metrics`
- `filter_cells`
- `detect_doublets`
- `remove_doublets`

### 归一化

- `normalize_shifted_log`
- `normalize_pearson_residuals`

### 特征选择

- `select_hvg`

### 降维

- `run_pca`
- `run_umap`

### 批次整合

- `run_harmony`
- `run_scvi`
- `run_scanorama`
- `run_bbknn`

### 聚类

- `run_leiden`
- `evaluate_clustering`

### 注释

- `run_celltypist`
- `validate_markers`

### 差异分析

- `run_rank_genes`
- `run_pseudobulk_de`

### 通路与 TF 活性

- `run_decoupler_pathway`
- `run_decoupler_tf`

### 扰动分析

- `run_augur`
- `run_mixscape`

## 安装

### 环境要求

- Python `>= 3.10`
- 建议使用独立虚拟环境

### 安装项目

```bash
git clone https://github.com/<your-org>/scAgent.git
cd scAgent
pip install -e .
```

安装开发依赖：

```bash
pip install -e ".[dev]"
```

如果你修改了包名、入口脚本或依赖，建议重新执行一次：

```bash
pip install -e .
```

## 配置说明

默认配置文件位于：

```text
configs/default.yaml
```

当前主要配置块包括：

### `llm`

用于控制大模型提供商和模型参数。

常见字段：

- `provider`
- `model`
- `temperature`
- `max_tokens`
- `base_url`
- `api_key`

### `qc`

控制 QC 阈值和线粒体基因前缀：

- `mito_prefix`
- `mad_n_genes`
- `mad_n_counts`
- `mad_pct_mito`
- `min_genes`
- `min_cells`

### `doublet`

- `expected_rate`
- `score_threshold`

### `normalization`

- `method`
- `target_sum`

### `feature`

- `method`
- `n_top_genes`

### `integration`

- `method`
- `batch_key`

### `clustering`

- `resolution_range`
- `resolution_steps`
- `n_neighbors`

### `annotation`

- `celltypist_model`

### `de`

- `method`
- `groupby`
- `pseudobulk`
- `sample_key`

### `perturbation`

- `perturbation_key`
- `control_label`

### `hitl`

- 是否启用人工审核

## 命令行用法

### 运行完整流程

```bash
scagent run data/sample.h5ad
```

### 禁用 HITL，完全自动运行

```bash
scagent run data/sample.h5ad --no-hitl
```

### 指定自定义配置文件

```bash
scagent run data/sample.h5ad --config configs/my_config.yaml
```

### 指定输出目录

```bash
scagent run data/sample.h5ad --output results/
```

### 恢复中断任务

```bash
scagent resume <thread-id>
```

## 输入与输出

### 支持的输入格式

- `.h5ad`
- 10x `mtx`
- 10x `h5`
- 多样本目录模式

### 默认输出目录

```text
./scagent_output
```

典型输出包括：

- `final.h5ad`
- `obs_metadata.csv`
- `summary.json`
- `checkpoints/`
- `figures/`
- `tables/`
- `checkpoints.db`

## 如何新增一个工具

新增工具时，建议遵循项目当前约定：

1. 在 `src/scagent/tools/` 下创建或编辑对应模块
2. 使用 `@tool` 装饰器
3. 第一个参数必须是 `adata_path: str`
4. 返回值必须是字符串摘要
5. 使用 `try/except` 包裹主体逻辑
6. 失败时返回 `f"ERROR: {e}"`
7. 使用 `structlog.get_logger()` 打日志
8. 在 `src/scagent/tools/__init__.py` 中把它加入 `ALL_TOOLS`

推荐的实现模式如下：

```python
from langchain_core.tools import tool

@tool
def my_tool(adata_path: str, some_param: int = 10) -> str:
    try:
        # 1. 读取 h5ad
        # 2. 执行分析
        # 3. 写回 h5ad
        # 4. 返回摘要
        return "Tool executed successfully."
    except Exception as e:
        return f"ERROR: {e}"
```

## 测试

运行测试：

```bash
pytest tests/ -v
```

查看覆盖率：

```bash
pytest tests/ -v --cov=scagent
```

当前测试主要覆盖：

- 配置加载
- 图路由逻辑
- HITL 判断
- 部分基础工具

测试使用的小型 AnnData fixture 位于 `tests/conftest.py`，大约包含：

- 200 到 300 个细胞
- 100 个基因
- 批次和样本元数据

## 适用场景

这个项目特别适合以下情况：

- 想搭建一个可扩展的单细胞分析 agent
- 想把 LangGraph 与生物信息分析工具结合起来
- 想实现一个“可中断、可恢复、可审核”的自主分析流程
- 想在单细胞分析中引入 LLM 决策层

## 当前限制

在使用前也建议注意几点：

- 项目依赖较重，安装环境要求相对高
- 不同 provider 的工具调用能力和稳定性可能有差异
- 某些高级分析步骤依赖外部模型、数据库或较长运行时间
- 是否真的“全自动可用”，仍然依赖你给的数据质量和元数据完整性
- 扰动分析、pseudobulk 等模块对输入元数据要求更高

## 后续可扩展方向

如果你打算继续开发，这个项目还可以往这些方向增强：

- 增加更多注释模型或 marker 数据库
- 增加自动报告生成
- 增加更多 QC 可视化与诊断图
- 增加多轮 agent 自我校验机制
- 增加 benchmark、评估和可复现实验脚本
- 增加 Web UI 或 notebook 交互层

## License

MIT
