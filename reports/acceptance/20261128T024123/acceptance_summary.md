# 项目验收记录

生成时间：2026-11-28T02:41:23.268288+08:00。总体状态：**PASS**。

数据版本：`reviews_v1_ba7e1292dcabb5e3`；模型运行：`20261127T180800Z_bert_b0c95701`。
Python：3.12.16；[完整验收 JSON](../../acceptance/20261128T024123/acceptance.json)。

## 检查结果

| 检查 | 状态 | 实测耗时 / 日志 |
| --- | --- | --- |
| tests | PASS | 59.6 秒 / [日志](../../acceptance/20261128T024123/tests.log) |
| dependencies | PASS | 0.9 秒 / [日志](../../acceptance/20261128T024123/dependencies.log) |
| types | PASS | 1.3 秒 / [日志](../../acceptance/20261128T024123/types.log) |
| import_idempotency | PASS | 1.9 秒 / [日志](../../acceptance/20261128T024123/import_idempotency.log) |
| cleaning_reproducibility | PASS | 5.6 秒 / [日志](../../acceptance/20261128T024123/cleaning_reproducibility.log) |
| validation_evaluation | PASS | 69.0 秒 / [日志](../../acceptance/20261128T024123/validation_evaluation.log) |
| test_evaluation | PASS | 119.8 秒 / [日志](../../acceptance/20261128T024123/test_evaluation.log) |
| sql_report | PASS | 22.2 秒 / [日志](../../acceptance/20261128T024123/sql_report.log) |
| business_row_counts_unchanged | PASS | — |
| artifact_hash_bert | PASS | — |
| artifact_hash_tfidf_lr | PASS | — |
| artifact_hash_majority | PASS | — |
| isolated_test_schemas_removed | PASS | — |

测试报告：33 项，失败 0，错误 0，跳过 0。

## 数据与重复运行

| 表 | 运行前 | 运行后 |
| --- | ---: | ---: |
| raw_reviews | 62,774 | 62,774 |
| reviews | 62,702 | 62,702 |
| predictions | 56,433 | 56,433 |
| annotations | 0 | 0 |

训练集 43,891 条；验证集 9,405 条。
写入测试在独立 schema 的事务内执行并回滚；真实复核历史不写入测试记录。

## 模型实测指标

指标来自当前清单对应的评估文件，是否通过重算核对以本次检查结果为准。

| 集合 | 模型 | 样本数 | Accuracy | Macro-F1 | 证据 |
| --- | --- | ---: | ---: | ---: | --- |
| validation | bert | 9,405 | 0.949708 | 0.949703 | [JSON](../../20261127T180800Z_bert_b0c95701_validation/bert_metrics.json) |
| validation | tfidf_lr | 9,405 | 0.937799 | 0.937798 | [JSON](../../20261127T180800Z_bert_b0c95701_validation/tfidf_lr_metrics.json) |
| validation | majority | 9,405 | 0.505369 | 0.335711 | [JSON](../../20261127T180800Z_bert_b0c95701_validation/majority_metrics.json) |
| test | bert | 9,406 | 0.946949 | 0.946947 | [JSON](../../20261127T180800Z_bert_b0c95701_test/bert_metrics.json) |
| test | tfidf_lr | 9,406 | 0.932277 | 0.932275 | [JSON](../../20261127T180800Z_bert_b0c95701_test/tfidf_lr_metrics.json) |
| test | majority | 9,406 | 0.505422 | 0.335734 | [JSON](../../20261127T180800Z_bert_b0c95701_test/majority_metrics.json) |

## BERT 训练与选择

预训练模型：google-bert/bert-base-chinese；revision：`8f23c25b06e129b6c986331a13d8d025a92cf0ea`。
GPU：NVIDIA GeForce RTX 5070 Ti Laptop GPU；2 轮，batch size 16，最长 128 token，学习率 2e-05。
按验证集 Macro-F1 选择第 2 轮；训练及重载核对用时 27.6 分钟（不包含首次下载）。

| 轮次 | 训练损失 | 验证集 Macro-F1 | 累计秒数 |
| --- | ---: | ---: | ---: |
| 1 | 0.226825 | 0.943753 | 791.1 |
| 2 | 0.134262 | 0.949703 | 1604.5 |

## 成果入口与范围

- [SQL 核对、模型比较、复核候选与索引实测](../../sql_analysis_notes.md)。
- [数据库关系图与流程](../../../docs/architecture.md)、[演示路线](../../../docs/demo_guide.md)。
- [真实页面截图](../../../docs/images/)。页面写入逻辑由隔离事务测试覆盖。

本次核验当前机器上的重复导入、清洗复现、模型重载、预测幂等性、数据库约束及页面流程。未进行全新操作系统安装演练，也未重新训练传统模型的全部候选参数。
BERT 的检查点选择只使用验证集；测试集用于最终评估，不用于调参。概率未做校准，长文本会截断。类别比例与原标签仅代表这份语料；存在标签噪声的可能，不据此推断真实市场口碑。
