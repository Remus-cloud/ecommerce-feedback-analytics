# SQL 分析结果记录


- 生成时间：2026-11-26T20:21:43.191054+00:00

- 分析运行：20261126T202143191054Z_6db8f9c7

- 训练运行：20261126T181956Z_d5c1932d

- 数据版本：reviews_v1_ba7e1292dcabb5e3

- 集合：validation；原始标签 0=负向、1=正向

- 模型 A：tfidf_lr_20261126T181956Z_d5c1932d

- 模型 B：majority_20261126T181956Z_d5c1932d

- 验收状态：PASS


## 1. 类别分布


当前 SQL 范围共 9,405 条；清洗报告记录的该集合数量：9405。

标签分布仅描述本语料，不代表真实市场好评率。


| category_name | sample_count | positive_count | negative_count | positive_percentage |
| --- | --- | --- | --- | --- |
| 酒店 | 1500 | 750 | 750 | 50.00 |
| 平板 | 1500 | 750 | 750 | 50.00 |
| 水果 | 1498 | 749 | 749 | 50.00 |
| 洗发水 | 1497 | 748 | 749 | 49.97 |
| 衣服 | 1496 | 748 | 748 | 50.00 |
| 计算机 | 596 | 298 | 298 | 50.00 |
| 书籍 | 578 | 315 | 263 | 54.50 |
| 手机 | 349 | 175 | 174 | 50.14 |
| 蒙牛 | 305 | 149 | 156 | 48.85 |
| 热水器 | 86 | 71 | 15 | 82.56 |


## 2. 评估指标与 SQL / Python 核对


正向为类别 1；Macro-F1 对标签 0、1 等权平均，零分母按 0 处理。SQL 保留六位小数，浮点核对容差为 0.00000051；数量必须完全一致。

Python 使用现有 calculate_metrics 对本次数据库预测重新计算，另核对原 evaluate.py 保存的总体 JSON 和分类别 CSV。


| model_role | version_name | category_name | sample_count | tn | fp | fn | tp | accuracy | precision_positive | recall_positive | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 全部类别 | 9405 | 4394 | 258 | 327 | 4426 | 0.937799 | 0.944919 | 0.931201 | 0.937798 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 书籍 | 578 | 215 | 48 | 19 | 296 | 0.884083 | 0.860465 | 0.939683 | 0.881761 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 平板 | 1500 | 725 | 25 | 45 | 705 | 0.953333 | 0.965753 | 0.940000 | 0.953325 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 手机 | 349 | 170 | 4 | 19 | 156 | 0.934097 | 0.975000 | 0.891429 | 0.933991 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 水果 | 1498 | 724 | 25 | 63 | 686 | 0.941255 | 0.964838 | 0.915888 | 0.941217 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 洗发水 | 1497 | 719 | 30 | 37 | 711 | 0.955244 | 0.959514 | 0.950535 | 0.955243 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 热水器 | 86 | 5 | 10 | 5 | 66 | 0.825581 | 0.868421 | 0.929577 | 0.648980 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 蒙牛 | 305 | 145 | 11 | 23 | 126 | 0.888525 | 0.919708 | 0.845638 | 0.888090 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 衣服 | 1496 | 722 | 26 | 24 | 724 | 0.966578 | 0.965333 | 0.967914 | 0.966577 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 计算机 | 596 | 267 | 31 | 31 | 267 | 0.895973 | 0.895973 | 0.895973 | 0.895973 |
| A | tfidf_lr_20261126T181956Z_d5c1932d | 酒店 | 1500 | 702 | 48 | 61 | 689 | 0.927333 | 0.934871 | 0.918667 | 0.927328 |
| B | majority_20261126T181956Z_d5c1932d | 全部类别 | 9405 | 0 | 4652 | 0 | 4753 | 0.505369 | 0.505369 | 1.000000 | 0.335711 |
| B | majority_20261126T181956Z_d5c1932d | 书籍 | 578 | 0 | 263 | 0 | 315 | 0.544983 | 0.544983 | 1.000000 | 0.352744 |
| B | majority_20261126T181956Z_d5c1932d | 平板 | 1500 | 0 | 750 | 0 | 750 | 0.500000 | 0.500000 | 1.000000 | 0.333333 |
| B | majority_20261126T181956Z_d5c1932d | 手机 | 349 | 0 | 174 | 0 | 175 | 0.501433 | 0.501433 | 1.000000 | 0.333969 |
| B | majority_20261126T181956Z_d5c1932d | 水果 | 1498 | 0 | 749 | 0 | 749 | 0.500000 | 0.500000 | 1.000000 | 0.333333 |
| B | majority_20261126T181956Z_d5c1932d | 洗发水 | 1497 | 0 | 749 | 0 | 748 | 0.499666 | 0.499666 | 1.000000 | 0.333185 |
| B | majority_20261126T181956Z_d5c1932d | 热水器 | 86 | 0 | 15 | 0 | 71 | 0.825581 | 0.825581 | 1.000000 | 0.452229 |
| B | majority_20261126T181956Z_d5c1932d | 蒙牛 | 305 | 0 | 156 | 0 | 149 | 0.488525 | 0.488525 | 1.000000 | 0.328194 |
| B | majority_20261126T181956Z_d5c1932d | 衣服 | 1496 | 0 | 748 | 0 | 748 | 0.500000 | 0.500000 | 1.000000 | 0.333333 |
| B | majority_20261126T181956Z_d5c1932d | 计算机 | 596 | 0 | 298 | 0 | 298 | 0.500000 | 0.500000 | 1.000000 | 0.333333 |
| B | majority_20261126T181956Z_d5c1932d | 酒店 | 1500 | 0 | 750 | 0 | 750 | 0.500000 | 0.500000 | 1.000000 | 0.333333 |


| model_role | category_name | sql_vs_python | saved_vs_current | details |
| --- | --- | --- | --- | --- |
| A | 全部类别 | PASS | PASS |  |
| A | 酒店 | PASS | PASS |  |
| A | 平板 | PASS | PASS |  |
| A | 水果 | PASS | PASS |  |
| A | 洗发水 | PASS | PASS |  |
| A | 衣服 | PASS | PASS |  |
| A | 计算机 | PASS | PASS |  |
| A | 书籍 | PASS | PASS |  |
| A | 手机 | PASS | PASS |  |
| A | 蒙牛 | PASS | PASS |  |
| A | 热水器 | PASS | PASS |  |
| B | 全部类别 | PASS | PASS |  |
| B | 酒店 | PASS | PASS |  |
| B | 平板 | PASS | PASS |  |
| B | 水果 | PASS | PASS |  |
| B | 洗发水 | PASS | PASS |  |
| B | 衣服 | PASS | PASS |  |
| B | 计算机 | PASS | PASS |  |
| B | 书籍 | PASS | PASS |  |
| B | 手机 | PASS | PASS |  |
| B | 蒙牛 | PASS | PASS |  |
| B | 热水器 | PASS | PASS |  |


## 3. 同一批样本的模型比较


共同样本为 A、B 均有预测的评论交集。改善指 B 错而 A 对；退步指 B 对而 A 错；准确率差值为 A 减 B，单位为百分点。


| scope_count | paired_count | both_correct | only_a_correct | only_b_correct | both_wrong | disagreement_count | a_accuracy_percentage | b_accuracy_percentage | accuracy_gain_percentage_points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9405 | 9405 | 4426 | 4394 | 327 | 258 | 4721 | 93.78 | 50.54 | 43.24 |


## 4. 待复核候选


规则：模型 A 与原标签不一致，且没有人工复核记录；按预测类别概率降序、review_id 升序，每类最多 5 条。预测概率未经校准，分歧也可能来自原标签错误。


本次共选出 50 条；以下展示最多 10 条，完整记录见 CSV。


| category_name | review_rank | review_id | original_label | predicted_label | predicted_confidence | cleaned_text |
| --- | --- | --- | --- | --- | --- | --- |
| 计算机 | 1 | 51351 | 0 | 1 | 0.9804 | 不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错不错 |
| 计算机 | 2 | 48765 | 1 | 0 | 0.9773 | 问题多.刚买回来光驱弹不出来,必须用针弄出来!无奈之下第二天就去了维修站拆机修了,但有事还是不灵,后来又发现待机无法唤醒!打了客服电话说要我刷主板!如拿他那修机器还拿不回来!明显主板有问题 |
| 计算机 | 3 | 48748 | 1 | 0 | 0.9750 | 便宜,便宜没好货。唉 蕊片太次了,不散热,开机不到几分钟,就有吵音 只有3个USB |
| 计算机 | 4 | 52665 | 0 | 1 | 0.9667 | 东西还不错 可以 小巧 东西还不错 可以 小巧 东西还不错 可以 小巧 |
| 计算机 | 5 | 50506 | 1 | 0 | 0.9504 | 1G内存慢了一点;反面感觉少一个螺丝,不知本身就没有的,vista不会用,明天就换成XP |
| 酒店 | 1 | 59815 | 0 | 1 | 0.9630 | 不错的,我每次来都住这里,每次都不错 |
| 酒店 | 2 | 62459 | 0 | 1 | 0.9431 | 普通的一间酒店,地理位置还算较方便,这个价格性价比还是不错的,酒店的服务有点欠缺,之前订的两间标准间,但是同事办理入住都变成单人间了,让两个男生住一间房,后来致电携程很快的妥善解决了!携程的服务质量还是非常赞的!如果只是出差办个事,简单住住这个酒店还是可以的。 |
| 酒店 | 3 | 59381 | 0 | 1 | 0.9281 | 酒店地理位置比较好,交通非常便利。美中不足的是设施和服务希望更好些,虽然酒店比较老,但是还是需要与时俱进。 |
| 酒店 | 4 | 54025 | 1 | 0 | 0.9204 | 住标c,不要住在靠康乐中心那头,泵房太吵了,估计专留给携程的,入住时说是2楼都有噪音,观察下来,根本不是,就2楼面对泵房的几间才吵. |
| 酒店 | 5 | 56327 | 1 | 0 | 0.9131 | 的确像很多网友说的,硬件设施不错,但服务太差!只能有招待所的水平!前台小姐听不懂chick in 是什么意思,没想法!因为我的信用卡不是国际卡,所以没有visa或master的标志,竟 |


## 5. 缺失预测


| model_role | model_id | version_name | expected_count | prediction_count | missing_count |
| --- | --- | --- | --- | --- | --- |
| A | 1 | tfidf_lr_20261126T181956Z_d5c1932d | 9405 | 9405 | 0 |
| B | 2 | majority_20261126T181956Z_d5c1932d | 9405 | 9405 | 0 |


A、B 合计缺失记录：0 条。


## 6. 人工复核历史


本次范围内 0 条；全库 0 条。当前范围尚无人工复核记录，未生成虚构复核案例。


无记录。


## 7. 索引实验


状态：COMPLETED。

执行时间中位数：添加索引前 1.771 ms，添加后 1.825 ms。本次测量没有观察到更低耗时。

沿用当前统计信息和现有索引；每阶段预热一次，再重复测量。缓存、测量顺序和并发负载会影响耗时，本次结果不代表普遍加速。

范围：本次数据版本 / 集合，类别 手机，匹配 349 条，返回最多 50 条。

每阶段预热 1 次，记录 5 次；计划和各轮耗时完整保存于 index_experiment.json。

临时实验索引已回滚，现有索引保持原样。


```sql
SELECT review_id, original_label, LEFT(cleaned_text, 100) AS text_preview
        FROM efa_scope WHERE category_name = '手机'
        ORDER BY review_id LIMIT 50;
CREATE INDEX "efa_report_probe_35fb7230a4d2" ON public.reviews (data_version, dataset_split, category_id, review_id);
```


### 添加前执行计划（第一轮）


```json
{
  "Plan": {
    "Node Type": "Limit",
    "Parallel Aware": false,
    "Async Capable": false,
    "Startup Cost": 0.29,
    "Total Cost": 246.35,
    "Plan Rows": 50,
    "Plan Width": 42,
    "Actual Startup Time": 1.548,
    "Actual Total Time": 1.607,
    "Actual Rows": 50.0,
    "Actual Loops": 1,
    "Disabled": false,
    "Shared Hit Blocks": 822,
    "Shared Read Blocks": 0,
    "Shared Dirtied Blocks": 0,
    "Shared Written Blocks": 0,
    "Local Hit Blocks": 0,
    "Local Read Blocks": 0,
    "Local Dirtied Blocks": 0,
    "Local Written Blocks": 0,
    "Temp Read Blocks": 0,
    "Temp Written Blocks": 0,
    "Plans": [
      {
        "Node Type": "Nested Loop",
        "Parent Relationship": "Outer",
        "Parallel Aware": false,
        "Async Capable": false,
        "Join Type": "Inner",
        "Startup Cost": 0.29,
        "Total Cost": 4685.25,
        "Plan Rows": 952,
        "Plan Width": 42,
        "Actual Startup Time": 1.548,
        "Actual Total Time": 1.605,
        "Actual Rows": 50.0,
        "Actual Loops": 1,
        "Disabled": false,
        "Inner Unique": true,
        "Join Filter": "(c.category_id = r.category_id)",
        "Rows Removed by Join Filter": 2078,
        "Shared Hit Blocks": 822,
        "Shared Read Blocks": 0,
        "Shared Dirtied Blocks": 0,
        "Shared Written Blocks": 0,
        "Local Hit Blocks": 0,
        "Local Read Blocks": 0,
        "Local Dirtied Blocks": 0,
        "Local Written Blocks": 0,
        "Temp Read Blocks": 0,
        "Temp Written Blocks": 0,
        "Plans": [
          {
            "Node Type": "Index Scan",
            "Parent Relationship": "Outer",
            "Parallel Aware": false,
            "Async Capable": false,
            "Scan Direction": "Forward",
            "Index Name": "reviews_pkey",
            "Relation Name": "reviews",
            "Alias": "r",
            "Startup Cost": 0.29,
            "Total Cost": 4538.94,
            "Plan Rows": 9520,
            "Plan Width": 176,
            "Actual Startup Time": 0.006,
            "Actual Total Time": 1.311,
            "Actual Rows": 2128.0,
            "Actual Loops": 1,
            "Disabled": false,
            "Filter": "((data_version = 'reviews_v1_ba7e1292dcabb5e3'::text) AND (dataset_split = 'validation'::text))",
            "Rows Removed by Filter": 12061,
            "Index Searches": 1,
            "Shared Hit Blocks": 821,
            "Shared Read Blocks": 0,
            "Shared Dirtied Blocks": 0,
            "Shared Written Blocks": 0,
            "Local Hit Blocks": 0,
            "Local Read Blocks": 0,
            "Local Dirtied Blocks": 0,
            "Local Written Blocks": 0,
            "Temp Read Blocks": 0,
            "Temp Written Blocks": 0
          },
          {
            "Node Type": "Materialize",
            "Parent Relationship": "Inner",
            "Parallel Aware": false,
            "Async Capable": false,
            "Startup Cost": 0.0,
            "Total Cost": 1.13,
            "Plan Rows": 1,
            "Plan Width": 8,
            "Actual Startup Time": 0.0,
            "Actual Total Time": 0.0,
            "Actual Rows": 1.0,
            "Actual Loops": 2128,
            "Disabled": false,
            "Storage": "Memory",
            "Maximum Storage": 17,
            "Shared Hit Blocks": 1,
            "Shared Read Blocks": 0,
            "Shared Dirtied Blocks": 0,
            "Shared Written Blocks": 0,
            "Local Hit Blocks": 0,
            "Local Read Blocks": 0,
            "Local Dirtied Blocks": 0,
            "Local Written Blocks": 0,
            "Temp Read Blocks": 0,
            "Temp Written Blocks": 0,
            "Plans": [
              {
                "Node Type": "Seq Scan",
                "Parent Relationship": "Outer",
                "Parallel Aware": false,
                "Async Capable": false,
                "Relation Name": "categories",
                "Alias": "c",
                "Startup Cost": 0.0,
                "Total Cost": 1.12,
                "Plan Rows": 1,
                "Plan Width": 8,
                "Actual Startup Time": 0.004,
                "Actual Total Time": 0.004,
                "Actual Rows": 1.0,
                "Actual Loops": 1,
                "Disabled": false,
                "Filter": "(category_name = '手机'::text)",
                "Rows Removed by Filter": 9,
                "Shared Hit Blocks": 1,
                "Shared Read Blocks": 0,
                "Shared Dirtied Blocks": 0,
                "Shared Written Blocks": 0,
                "Local Hit Blocks": 0,
                "Local Read Blocks": 0,
                "Local Dirtied Blocks": 0,
                "Local Written Blocks": 0,
                "Temp Read Blocks": 0,
                "Temp Written Blocks": 0
              }
            ]
          }
        ]
      }
    ]
  },
  "Planning": {
    "Shared Hit Blocks": 4,
    "Shared Read Blocks": 0,
    "Shared Dirtied Blocks": 0,
    "Shared Written Blocks": 0,
    "Local Hit Blocks": 0,
    "Local Read Blocks": 0,
    "Local Dirtied Blocks": 0,
    "Local Written Blocks": 0,
    "Temp Read Blocks": 0,
    "Temp Written Blocks": 0
  },
  "Planning Time": 0.089,
  "Triggers": [],
  "Execution Time": 1.616
}
```


### 添加后执行计划（第一轮）


```json
{
  "Plan": {
    "Node Type": "Limit",
    "Parallel Aware": false,
    "Async Capable": false,
    "Startup Cost": 0.29,
    "Total Cost": 246.35,
    "Plan Rows": 50,
    "Plan Width": 42,
    "Actual Startup Time": 1.752,
    "Actual Total Time": 1.815,
    "Actual Rows": 50.0,
    "Actual Loops": 1,
    "Disabled": false,
    "Shared Hit Blocks": 822,
    "Shared Read Blocks": 0,
    "Shared Dirtied Blocks": 0,
    "Shared Written Blocks": 0,
    "Local Hit Blocks": 0,
    "Local Read Blocks": 0,
    "Local Dirtied Blocks": 0,
    "Local Written Blocks": 0,
    "Temp Read Blocks": 0,
    "Temp Written Blocks": 0,
    "Plans": [
      {
        "Node Type": "Nested Loop",
        "Parent Relationship": "Outer",
        "Parallel Aware": false,
        "Async Capable": false,
        "Join Type": "Inner",
        "Startup Cost": 0.29,
        "Total Cost": 4685.25,
        "Plan Rows": 952,
        "Plan Width": 42,
        "Actual Startup Time": 1.752,
        "Actual Total Time": 1.812,
        "Actual Rows": 50.0,
        "Actual Loops": 1,
        "Disabled": false,
        "Inner Unique": true,
        "Join Filter": "(r.category_id = c.category_id)",
        "Rows Removed by Join Filter": 2078,
        "Shared Hit Blocks": 822,
        "Shared Read Blocks": 0,
        "Shared Dirtied Blocks": 0,
        "Shared Written Blocks": 0,
        "Local Hit Blocks": 0,
        "Local Read Blocks": 0,
        "Local Dirtied Blocks": 0,
        "Local Written Blocks": 0,
        "Temp Read Blocks": 0,
        "Temp Written Blocks": 0,
        "Plans": [
          {
            "Node Type": "Index Scan",
            "Parent Relationship": "Outer",
            "Parallel Aware": false,
            "Async Capable": false,
            "Scan Direction": "Forward",
            "Index Name": "reviews_pkey",
            "Relation Name": "reviews",
            "Alias": "r",
            "Startup Cost": 0.29,
            "Total Cost": 4538.94,
            "Plan Rows": 9520,
            "Plan Width": 176,
            "Actual Startup Time": 0.006,
            "Actual Total Time": 1.498,
            "Actual Rows": 2128.0,
            "Actual Loops": 1,
            "Disabled": false,
            "Filter": "((data_version = 'reviews_v1_ba7e1292dcabb5e3'::text) AND (dataset_split = 'validation'::text))",
            "Rows Removed by Filter": 12061,
            "Index Searches": 1,
            "Shared Hit Blocks": 821,
            "Shared Read Blocks": 0,
            "Shared Dirtied Blocks": 0,
            "Shared Written Blocks": 0,
            "Local Hit Blocks": 0,
            "Local Read Blocks": 0,
            "Local Dirtied Blocks": 0,
            "Local Written Blocks": 0,
            "Temp Read Blocks": 0,
            "Temp Written Blocks": 0
          },
          {
            "Node Type": "Materialize",
            "Parent Relationship": "Inner",
            "Parallel Aware": false,
            "Async Capable": false,
            "Startup Cost": 0.0,
            "Total Cost": 1.13,
            "Plan Rows": 1,
            "Plan Width": 8,
            "Actual Startup Time": 0.0,
            "Actual Total Time": 0.0,
            "Actual Rows": 1.0,
            "Actual Loops": 2128,
            "Disabled": false,
            "Storage": "Memory",
            "Maximum Storage": 17,
            "Shared Hit Blocks": 1,
            "Shared Read Blocks": 0,
            "Shared Dirtied Blocks": 0,
            "Shared Written Blocks": 0,
            "Local Hit Blocks": 0,
            "Local Read Blocks": 0,
            "Local Dirtied Blocks": 0,
            "Local Written Blocks": 0,
            "Temp Read Blocks": 0,
            "Temp Written Blocks": 0,
            "Plans": [
              {
                "Node Type": "Seq Scan",
                "Parent Relationship": "Outer",
                "Parallel Aware": false,
                "Async Capable": false,
                "Relation Name": "categories",
                "Alias": "c",
                "Startup Cost": 0.0,
                "Total Cost": 1.12,
                "Plan Rows": 1,
                "Plan Width": 8,
                "Actual Startup Time": 0.004,
                "Actual Total Time": 0.004,
                "Actual Rows": 1.0,
                "Actual Loops": 1,
                "Disabled": false,
                "Filter": "(category_name = '手机'::text)",
                "Rows Removed by Filter": 9,
                "Shared Hit Blocks": 1,
                "Shared Read Blocks": 0,
                "Shared Dirtied Blocks": 0,
                "Shared Written Blocks": 0,
                "Local Hit Blocks": 0,
                "Local Read Blocks": 0,
                "Local Dirtied Blocks": 0,
                "Local Written Blocks": 0,
                "Temp Read Blocks": 0,
                "Temp Written Blocks": 0
              }
            ]
          }
        ]
      }
    ]
  },
  "Planning": {
    "Shared Hit Blocks": 4,
    "Shared Read Blocks": 0,
    "Shared Dirtied Blocks": 0,
    "Shared Written Blocks": 0,
    "Local Hit Blocks": 0,
    "Local Read Blocks": 0,
    "Local Dirtied Blocks": 0,
    "Local Written Blocks": 0,
    "Temp Read Blocks": 0,
    "Temp Written Blocks": 0
  },
  "Planning Time": 0.122,
  "Triggers": [],
  "Execution Time": 1.825
}
```


## 8. 验收与证据


| check | status |
| --- | --- |
| 样本总数与清洗 / 划分记录一致 | PASS |
| 模型 A、B 预测齐全 | PASS |
| 总体及分类别 SQL / Python 指标一致 | PASS |
| 本次指标与原 Python 报告一致 | PASS |
| 共同样本覆盖完整分析范围 | PASS |
| 实测索引前后计划并回滚实验索引 | PASS |


报告刷新模型与复核表的规划统计信息，不修改业务记录；SQL 临时视图随连接关闭释放。每次报告使用一个可重复读快照，索引创建仅用于可回滚的测量。

本次产物目录：reports/sql_analysis_runs/20261126T202143191054Z_6db8f9c7

目录中保留实际执行 SQL、输入文件哈希、CSV、完整 JSON 和执行计划。验证集用于日常分析；测试集报告只用于最终评估，避免据此调参。
