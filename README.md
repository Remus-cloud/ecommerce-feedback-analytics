# ecommerce-feedback-analytics

**中文电商评论情感分析与 SQL 分析系统**

将评论数据导入 PostgreSQL，比较 TF-IDF 与中文 BERT 的情感分类效果，通过 Streamlit 检索评论、查看评估结果并记录人工复核。训练、预测和分析结果均关联数据与模型版本。

[安装与复现](docs/reproduction.md) · [数据库设计](docs/architecture.md) · [SQL 分析报告](reports/sql_analysis_notes.md) · [验证记录](reports/acceptance_summary.md)

## 功能

| 功能 | 可以做什么 |
| --- | --- |
| 数据概览 | 查看类别、正负标签、数据划分和清洗结果 |
| 评论检索 | 按类别、标签、数据集合和关键词筛选，分页查看评论及预测 |
| 单条预测 | 输入中文评论，使用 TF-IDF 或 BERT 预测正负情感 |
| 模型评估 | 对比相同样本上的模型指标，查看混淆矩阵和分类别表现 |
| 人工复核 | 查看分歧案例，保存判断、原因与复核人，保留历史记录 |
| 自动报告 | 核对 SQL 与 Python 指标，保存模型比较、预测覆盖和索引实验结果 |

<details>
<summary>查看 BERT 预测页面</summary>

![BERT 单条评论预测](docs/images/03-bert-prediction.png)

</details>

更多截图：[数据概览](docs/images/01-overview.png) · [评论检索](docs/images/02-search.png) · [模型评估](docs/images/04-model-evaluation.png) · [人工复核](docs/images/05-annotation.png)。

## 模型结果

在同一份固定数据划分上评估，标签约定为 `0 = 负向`、`1 = 正向`。Macro F1 分别计算两个类别的 F1 后取平均，兼顾正负类表现。

| 模型 | 验证集 Macro F1 | 测试集 Macro F1 | 测试集准确率 |
| --- | ---: | ---: | ---: |
| 多数类对照 | 0.3357 | 0.3357 | 50.54% |
| 字符级 TF-IDF + 逻辑回归 | 0.9378 | 0.9323 | 93.23% |
| 中文 BERT | **0.9497** | **0.9469** | **94.69%** |

BERT 的测试集 Macro F1 比 TF-IDF 提升约 **1.47 个百分点**。训练与模型选择使用训练集和验证集，测试集用于最终评估。完整指标与训练记录见[验证报告](reports/acceptance_summary.md)。

数据来自 [online_shopping_10_cats](https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/online_shopping_10_cats)，覆盖书籍、手机、酒店等 10 个类别。

| 原始评论 | 清洗后评论 | 训练集 | 验证集 | 测试集 |
| ---: | ---: | ---: | ---: | ---: |
| 62,774 | 62,702 | 43,891 | 9,405 | 9,406 |

清洗排除空文本、冲突标签和重复文本；数据版本、清洗汇总及固定划分均有记录。

## 技术栈与设计

| 层次 | 技术与用途 |
| --- | --- |
| 数据处理 | Python、pandas、Unicode 文本规范化、SHA-256 去重与版本校验 |
| 传统 NLP | scikit-learn、字符级 TF-IDF、逻辑回归、Pipeline |
| 深度学习 | PyTorch、Hugging Face Transformers、中文 BERT、CUDA |
| 数据存储与分析 | PostgreSQL、psycopg、SQL 多表关联、CTE、条件聚合、窗口函数 |
| 交互页面 | Streamlit、查询缓存、模型缓存、图表与筛选表单 |
| 质量检查 | pytest、Streamlit AppTest、ty；浏览器流程通过 Playwright 检查 |

```mermaid
flowchart LR
    A[原始评论 CSV] --> B[PostgreSQL 原始表]
    B --> C[清洗与固定划分]
    C --> D[TF-IDF / BERT 训练]
    D --> E[模型登记与预测入库]
    E --> F[SQL 分析与指标核对]
    E --> G[Streamlit 页面]
    G --> H[人工复核历史]
    F --> I[版本化报告]
```

- **数据可追溯**：原始记录保留文件哈希与行号；预测关联评论和模型版本，重复运行会核对已有结果。
- **指标可核对**：SQL 计算总体与分类别指标，并与 Python 独立重算值、评估文件核对。
- **复核保留历史**：使用事务与行锁防止连续重复提交；复核不覆盖原始标签，测试集仅供查看。
- **性能有实测**：保存索引前后的执行计划和耗时；实验索引在测量后回滚，不预设索引一定加速。

六张核心表及其关系见[数据库设计](docs/architecture.md)。

## 本地运行

仓库包含源码、统计报告和页面截图。原始 CSV、训练权重、数据库内容及 `.env` 需在本地准备。

**首次使用**：按照[安装与复现指南](docs/reproduction.md)完成环境安装、数据库初始化、数据导入和模型训练。TF-IDF 可以使用 CPU；当前 BERT 训练脚本要求可用的 CUDA GPU。

**已完成初始化**：激活已安装依赖的 Python 环境，在项目根目录运行：

```powershell
python -m streamlit run .\streamlit_app.py
```

打开终端显示的本机地址即可访问页面。已有数据和模型无需再次训练。页面操作示例见[演示指南](docs/demo_guide.md)。

## 测试与结果导出

```powershell
# 单元测试，不连接数据库
python -m pytest -q

# 集成测试，需要本地数据库和已训练的模型
python -m pytest -q --run-integration

# 完整验证，需要先完成验证集和测试集评估
python .\src\verify_project.py
```

完整验证会检查依赖、类型、数据导入与清洗复现、模型重载、预测一致性和 SQL 报告，自动保存 Markdown 汇总、JSON 结果及执行日志。数据库写入测试在隔离 schema 中执行并回滚。

2026-11-28 的本地验证结果为 **33 项测试通过，完整验证 PASS**。该记录对应 Windows 本地环境；尚未进行全新操作系统的安装演练。详见[验证记录](reports/acceptance_summary.md)。

| 产物 | 位置 |
| --- | --- |
| 验证汇总 | [reports/acceptance_summary.md](reports/acceptance_summary.md) |
| SQL 分析与索引实验 | [reports/sql_analysis_notes.md](reports/sql_analysis_notes.md) |
| 历次 SQL 报告 | [reports/sql_analysis_runs/](reports/sql_analysis_runs/) |
| 模型评估与训练记录 | [reports/](reports/) 下各运行目录 |

导出指定模型或数据集合的报告，见[报告生成说明](docs/reproduction.md#报告与验证)。

## 项目结构

```text
ecommerce-feedback-analytics/
├── streamlit_app.py       # 交互页面
├── src/                  # 导入、清洗、训练、推理、评估和报告
├── sql/                  # 建表、分析查询、索引实验
├── tests/                # 单元测试、数据库和页面测试
├── docs/                 # 复现指南、数据库设计、演示与截图
├── reports/              # 清洗汇总、指标、SQL 报告与验证记录
├── data/raw/             # 本地原始 CSV，不纳入 Git
├── models/               # 本地模型及训练清单，不纳入 Git
├── .env.example          # 数据库密码配置模板
└── requirements.txt      # 已验证环境的依赖版本
```

## 数据来源与适用范围

- 数据集：[ChineseNlpCorpus / online_shopping_10_cats](https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/online_shopping_10_cats)。仓库保留统计结果与少量分析案例，完整评论及清洗审计明细在本地生成。
- 预训练模型：[google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)，模型页标注 Apache-2.0；实际下载版本记录在训练参数中。
- 原数据缺少订单、金额、用户和日期等字段，分析范围为评论情感与模型表现。类别比例不能代表真实市场口碑，原始标签也可能存在噪声。
- BERT 默认最长输入为 128 token，超长部分会截断；输出概率未经校准。页面面向本地使用，尚未实现多用户认证或公网部署。
