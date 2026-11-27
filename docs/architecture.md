# 数据库与处理流程

每条原始 CSV 记录保留来源文件 SHA-256 和行号。清洗后的评论按版本固定划分，模型和预测均可回溯到具体版本。人工复核只追加历史，不直接覆盖原始标签。

```mermaid
erDiagram
    RAW_REVIEWS ||--o{ REVIEWS : "原始记录生成版本化样本"
    CATEGORIES ||--o{ REVIEWS : "分类"
    REVIEWS ||--o{ PREDICTIONS : "被预测"
    MODEL_VERSIONS ||--o{ PREDICTIONS : "产生预测"
    REVIEWS ||--o{ ANNOTATIONS : "追加复核"
    RAW_REVIEWS {
        bigint raw_review_id PK
        text source_file_hash "与 source_row 联合唯一"
        int source_row
        text raw_text
    }
    CATEGORIES {
        bigint category_id PK
        text category_name UK
    }
    REVIEWS {
        bigint review_id PK
        bigint raw_review_id FK
        bigint category_id FK
        smallint original_label
        text cleaned_text
        text text_hash
        text dataset_split
        text data_version "与 raw_review_id 联合唯一"
    }
    MODEL_VERSIONS {
        bigint model_id PK
        text version_name UK
        text algorithm
        jsonb hyperparameters
        text data_version
        text model_path
    }
    PREDICTIONS {
        bigint prediction_id PK
        bigint model_id FK "与 review_id 联合唯一"
        bigint review_id FK
        smallint predicted_label
        float positive_probability
    }
    ANNOTATIONS {
        bigint annotation_id PK
        bigint review_id FK
        smallint reviewed_label
        text reason
        text annotator
        timestamptz annotated_at
    }
```

模型表的 data_version 与评论版本的一致性由训练、评估和报告程序验证；数据库没有独立的数据版本表，因此这项不是数据库外键约束。

```mermaid
flowchart LR
    CSV[原始 CSV] --> RAW[raw_reviews]
    RAW --> CLEAN[清洗 / 冲突隔离 / 去重]
    CLEAN --> SPLIT[固定 train / validation / test]
    SPLIT --> TRAIN[TF-IDF 或中文 BERT 训练]
    TRAIN --> MODELS[模型文件 + 版本登记]
    MODELS --> EVAL[同范围评估 + 预测入库]
    EVAL --> SQL[SQL / Python 指标核对]
    SQL --> REPORT[版本化报告]
    EVAL --> APP[Streamlit 页面]
    APP --> REVIEW[人工复核历史]
```

## 文件职责

- src/import_data.py：原始导入、共享数据库连接。
- src/prepare_data.py：清洗、固定划分、审计报告。
- src/train_baseline.py：传统模型选择和登记。
- src/train_bert.py：仅使用训练集微调，按验证集选择检查点。
- src/model_runtime.py：校验模型文件或目录哈希，统一 sklearn / BERT 推理。
- src/evaluate.py：重新加载模型，生成预测和各粒度指标。
- src/export_sql_report.py：执行 SQL，核对范围，记录索引实验并回滚。
- src/annotation_service.py：复核验证、防重复、行锁；事务提交由调用方控制。
- src/verify_project.py：串联验收、核对业务行数，自动归档 JSON、测试日志和中文 Markdown 汇总。
- streamlit_app.py：页面导航、筛选、预测、评估、复核表单。

## 测试隔离

数据库写入测试在随机命名的 efa_acceptance_* schema 中使用真实建表脚本，全部位于最终强制回滚的事务里。业务 public 表不接收测试复核数据。真实页面测试主要执行查询、预测和无效输入检查。

## 已知边界

- 原始数据无用户、商品、订单、金额和时间字段，不支持真实销售额、复购或时间趋势分析。
- 标签是语料提供的标签，仍可能有噪声；报告不能当作市场满意度调查。
- BERT 最长输入默认 128 token，超出部分截断；训练成本和推理耗时高于 TF-IDF。
- 本机 GPU / 包版本固定有助于复现，但 GPU 浮点计算可能存在微小差异；不承诺跨硬件逐位一致。
- 页面为本地学习项目，尚未加入多用户登录、权限分级与公网部署配置。
