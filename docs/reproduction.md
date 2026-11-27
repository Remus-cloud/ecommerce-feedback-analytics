# 安装与复现

本指南说明如何从原始 CSV 建立本地数据库、训练模型、启动页面，并生成可核对的分析结果。

命令以 **Windows PowerShell** 为例，除环境创建外均在项目根目录执行。已有环境、数据或模型时，可直接跳到相应操作，不必重复初始化。

## 环境准备

需要 Python 3.12、PostgreSQL 和 Conda（或其他 Python 环境管理工具）。BERT 微调另需兼容 PyTorch 的 NVIDIA CUDA GPU。

已验证环境：Python 3.12.16、PyTorch 2.11.0+cu128、Transformers 4.57.6、Streamlit 1.67.0；精确包版本见 [requirements.txt](../requirements.txt)。BERT 训练使用 RTX 5070 Ti Laptop GPU（12 GB 显存）。

下载或克隆仓库，进入项目根目录。创建新的 Conda 环境时可以使用：

```powershell
conda create -n ecommerce-feedback-analytics python=3.12 -y
conda activate ecommerce-feedback-analytics
python -m pip install -r requirements.txt
python -m pip check
```

也可以使用已有的 Python 3.12 环境。若环境创建在自定义路径，使用 `conda activate` 加该环境的完整路径激活；环境无需放在项目目录内。

依赖清单包含官方 CUDA 12.8 PyTorch wheel 来源，适用于已验证的环境。其他操作系统或硬件需检查 PyTorch 构建兼容性；TF-IDF 不要求 GPU，已训练 BERT 的推理支持 CPU，但本项目的 BERT 训练入口要求 CUDA。

## 数据库与认证

当前程序使用以下连接配置：

| 配置 | 值 |
| --- | --- |
| 主机 | `127.0.0.1` |
| 端口 | `5432` |
| 数据库 | `ecommerce_feedback_analytics` |
| 用户 | `ecommerce_app` |
| 密码来源 | 本地 `.env` 中的 `PGPASSWORD`，或交互输入 |

在 pgAdmin 中使用管理员连接，创建可登录用户 `ecommerce_app`，设置密码；创建数据库 `ecommerce_feedback_analytics`，将其所有者设为该用户。

使用 `ecommerce_app` 连接该数据库，在查询工具中打开并执行 [sql/01_schema.sql](../sql/01_schema.sql)。如果 `psql` 已加入 PATH，也可使用：

```powershell
psql -h 127.0.0.1 -p 5432 -U ecommerce_app -d ecommerce_feedback_analytics -W -v ON_ERROR_STOP=1 -f .\sql\01_schema.sql
```

建表脚本只用于首次初始化，不是可重复执行的迁移脚本。已有数据库无需再次执行。

首次配置密码时，将模板复制为 `.env`：

```powershell
Copy-Item .env.example .env
```

在本地编辑 `.env`，填入项目数据库用户的密码：

```dotenv
PGPASSWORD=填写本地数据库密码
```

已有 `.env` 时直接使用现有文件，不要覆盖。`.env` 已被 Git 忽略。连接检查命令如下，该脚本会交互询问数据库密码：

```powershell
python .\src\check_db.py
```

当前只有密码从环境变量读取。若修改主机、端口、数据库名或用户名，需同步修改 `src/import_data.py`、`src/check_db.py` 和 `streamlit_app.py` 中的连接配置。

## 准备数据

从 [online_shopping_10_cats 数据集目录](https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/online_shopping_10_cats) 下载并解压 CSV，按以下路径放置：

```text
data/raw/online_shopping_10_cats.csv
```

该目录未纳入 Git，首次使用时需要自行创建。CSV 应包含 `cat`、`label`、`review` 三列。然后执行：

```powershell
python .\src\import_data.py
python .\src\prepare_data.py
```

导入按来源文件 SHA-256 和行号去重。清洗进行 Unicode NFKC 与空白规范化，隔离空文本、冲突标签并去除重复文本，再生成固定数据划分。

记录终端输出的 `data_version`，后续训练使用该值。依赖版本与清洗配置会影响数据版本，应以实际输出为准。

| 输出 | 用途 |
| --- | --- |
| `reports/cleaning_summary_<data_version>.json` | 数据版本、清洗数量与划分统计 |
| `reports/cleaning_audit_<data_version>.csv` | 逐条处理记录；包含完整评论，仅保留在本地 |

## 训练与评估

### TF-IDF 与多数类对照

把下面字符串替换为清洗程序输出的数据版本后执行：

```powershell
$dataVersion = '替换为实际数据版本'
python .\src\train_baseline.py --data-version $dataVersion
python .\src\evaluate.py --split validation --sql-report
python .\src\evaluate.py --split test
```

TF-IDF 使用字符级 1–3 gram，逻辑回归在验证集上选择参数。训练同时保存多数类对照、完整 Pipeline、模型哈希与数据库登记信息；运行清单位于 `models/latest_baseline_run.json`。

评估会将预测写入 PostgreSQL，并生成总体、分类别指标和验证集分歧案例。重复评估会核对已有预测，不重复插入。

### 中文 BERT

完成基线训练后，在同一数据版本与划分上微调 BERT：

```powershell
python .\src\train_bert.py --epochs 2 --batch-size 16 --max-length 128
python .\src\evaluate.py --manifest models/latest_bert_run.json --split validation --sql-report
python .\src\evaluate.py --manifest models/latest_bert_run.json --split test
```

首次运行会下载 [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)，缓存位于 `.cache/huggingface/`。程序记录下载 revision，仅使用训练集微调，按验证集 Macro F1 选择检查点，重载权重确认分数后登记模型。

`models/latest_bert_run.json` 引用 BERT、TF-IDF 和多数类对照三个模型，保留原基线清单。权重以 safetensors 保存，权重、配置和 tokenizer 文件共同参与目录哈希。

未配置 CUDA 时可以先使用基线模型及其页面功能，跳过 BERT 微调。

## 启动页面

完成至少一组模型的训练与评估后运行：

```powershell
python -m streamlit run .\streamlit_app.py
```

打开终端显示的本机地址。在侧栏选择数据版本和模型，再进入数据概览、评论检索、单条预测、模型评估或人工复核。

即时输入预测不会自动加入评估数据。人工复核仅允许训练集或验证集，保存为历史记录；它不会覆盖 `original_label`。若将复核结果用于重新训练，需要另行定义数据版本和评估基准。

## 报告与验证

导出传统模型对比：

```powershell
python .\src\export_sql_report.py
```

导出 BERT 与 TF-IDF 的验证集对比：

```powershell
python .\src\export_sql_report.py --manifest models/latest_bert_run.json --model-a-key bert --model-b-key tfidf_lr
```

若需要最终测试集报告，在上述命令末尾添加 `--split test`。日常错误分析使用验证集，避免根据测试集结果调参。

每次导出会保存独立的 `reports/sql_analysis_runs/<运行 ID>/`，包括 CSV、JSON、实际 SQL、输入文件哈希、索引实验计划和 Markdown。`reports/sql_analysis_notes.md` 指向最近一次生成的报告内容，报告会注明集合和模型范围。

SQL 指标与 Python 独立重算值、已保存评估文件三方核对。SQL 浮点容差为 `0.00000051`；混淆矩阵与样本数必须一致。BERT 重复推理允许微小概率差异（`rtol=1e-5`、`atol=1e-6`），预测标签仍需完全一致。

索引实验沿用已有索引，每阶段预热后重复测量，保存 `EXPLAIN ANALYZE` 结果；新增实验索引最终回滚。缓存和系统负载会影响耗时，报告按实测结果判断是否有收益。

完成验证集与测试集的首次评估后，可执行完整验证：

```powershell
python .\src\verify_project.py
```

默认选择存在的 BERT 清单，否则使用基线清单；也可显式指定：

```powershell
python .\src\verify_project.py --manifest models/latest_baseline_run.json
```

验证依次检查测试、依赖、类型、重复导入、清洗复现、验证集和测试集预测、SQL 报告、业务行数及模型文件哈希。任一检查失败时退出码非零，具体原因保存在对应日志中。

| 输出 | 内容 |
| --- | --- |
| `reports/acceptance/<时间戳>/` | 单次验证的日志、测试 XML、JSON 与 Markdown |
| `reports/acceptance/latest.json` | 最近一次验证的机器可读结果 |
| `reports/acceptance_summary.md` | 最近一次验证的可读汇总 |

单独运行测试：

```powershell
python -m pytest -q
python -m pytest -q --run-integration
```

默认测试不连接数据库；集成测试需要本地 `.env`、已初始化数据库与已训练模型。数据库写入测试使用独立 schema，在事务结束时回滚，不向业务表写入测试复核数据。

## 复现边界

- 仓库中的已有报告对应一次固定数据与模型运行。重新训练会产生新的运行 ID，速度和指标可能因环境变化而不同。
- 环境版本、随机种子和模型文件哈希用于追溯；不保证不同硬件上的 GPU 运算逐位相同。
- 当前验证覆盖既有 Windows 环境中的重跑和结果一致性；全新操作系统安装尚未实测。
- 数据和模型来源说明见 [README](../README.md)。项目未包含原始 CSV、训练权重、下载缓存或数据库备份，首次使用需要按本指南生成。
