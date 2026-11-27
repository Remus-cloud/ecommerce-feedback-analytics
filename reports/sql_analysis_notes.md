# SQL 分析结果记录


- 生成时间：2026-11-27T18:46:02.860712+00:00

- 分析运行：20261127T184602860712Z_3e00c7af

- 训练运行：20261127T180800Z_bert_b0c95701

- 数据版本：reviews_v1_ba7e1292dcabb5e3

- 集合：validation；原始标签 0=负向、1=正向

- 模型 A：bert_20261127T180800Z_bert_b0c95701

- 模型 B：tfidf_lr_20261126T181956Z_d5c1932d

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
| A | bert_20261127T180800Z_bert_b0c95701 | 全部类别 | 9405 | 4422 | 230 | 243 | 4510 | 0.949708 | 0.951477 | 0.948874 | 0.949703 |
| A | bert_20261127T180800Z_bert_b0c95701 | 书籍 | 578 | 233 | 30 | 12 | 303 | 0.927336 | 0.909910 | 0.961905 | 0.926254 |
| A | bert_20261127T180800Z_bert_b0c95701 | 平板 | 1500 | 734 | 16 | 31 | 719 | 0.968667 | 0.978231 | 0.958667 | 0.968664 |
| A | bert_20261127T180800Z_bert_b0c95701 | 手机 | 349 | 170 | 4 | 12 | 163 | 0.954155 | 0.976048 | 0.931429 | 0.954136 |
| A | bert_20261127T180800Z_bert_b0c95701 | 水果 | 1498 | 727 | 22 | 51 | 698 | 0.951268 | 0.969444 | 0.931909 | 0.951250 |
| A | bert_20261127T180800Z_bert_b0c95701 | 洗发水 | 1497 | 721 | 28 | 30 | 718 | 0.961256 | 0.962466 | 0.959893 | 0.961256 |
| A | bert_20261127T180800Z_bert_b0c95701 | 热水器 | 86 | 5 | 10 | 0 | 71 | 0.883721 | 0.876543 | 1.000000 | 0.717105 |
| A | bert_20261127T180800Z_bert_b0c95701 | 蒙牛 | 305 | 144 | 12 | 14 | 135 | 0.914754 | 0.918367 | 0.906040 | 0.914680 |
| A | bert_20261127T180800Z_bert_b0c95701 | 衣服 | 1496 | 719 | 29 | 21 | 727 | 0.966578 | 0.961640 | 0.971925 | 0.966577 |
| A | bert_20261127T180800Z_bert_b0c95701 | 计算机 | 596 | 271 | 27 | 23 | 275 | 0.916107 | 0.910596 | 0.922819 | 0.916104 |
| A | bert_20261127T180800Z_bert_b0c95701 | 酒店 | 1500 | 698 | 52 | 49 | 701 | 0.932667 | 0.930943 | 0.934667 | 0.932666 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 全部类别 | 9405 | 4394 | 258 | 327 | 4426 | 0.937799 | 0.944919 | 0.931201 | 0.937798 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 书籍 | 578 | 215 | 48 | 19 | 296 | 0.884083 | 0.860465 | 0.939683 | 0.881761 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 平板 | 1500 | 725 | 25 | 45 | 705 | 0.953333 | 0.965753 | 0.940000 | 0.953325 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 手机 | 349 | 170 | 4 | 19 | 156 | 0.934097 | 0.975000 | 0.891429 | 0.933991 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 水果 | 1498 | 724 | 25 | 63 | 686 | 0.941255 | 0.964838 | 0.915888 | 0.941217 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 洗发水 | 1497 | 719 | 30 | 37 | 711 | 0.955244 | 0.959514 | 0.950535 | 0.955243 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 热水器 | 86 | 5 | 10 | 5 | 66 | 0.825581 | 0.868421 | 0.929577 | 0.648980 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 蒙牛 | 305 | 145 | 11 | 23 | 126 | 0.888525 | 0.919708 | 0.845638 | 0.888090 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 衣服 | 1496 | 722 | 26 | 24 | 724 | 0.966578 | 0.965333 | 0.967914 | 0.966577 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 计算机 | 596 | 267 | 31 | 31 | 267 | 0.895973 | 0.895973 | 0.895973 | 0.895973 |
| B | tfidf_lr_20261126T181956Z_d5c1932d | 酒店 | 1500 | 702 | 48 | 61 | 689 | 0.927333 | 0.934871 | 0.918667 | 0.927328 |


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
| 9405 | 9405 | 8681 | 251 | 139 | 334 | 390 | 94.97 | 93.78 | 1.19 |


## 4. 待复核候选


规则：模型 A 与原标签不一致，且没有人工复核记录；按预测类别概率降序、review_id 升序，每类最多 5 条。预测概率未经校准，分歧也可能来自原标签错误。


本次共选出 50 条；以下展示最多 10 条，完整记录见 CSV。


| category_name | review_rank | review_id | original_label | predicted_label | predicted_confidence | cleaned_text |
| --- | --- | --- | --- | --- | --- | --- |
| 计算机 | 1 | 51149 | 0 | 1 | 0.9986 | 用了半个月了,感觉就一个字:爽!做工好,价格低,配送快,没话说了,一个字:好! |
| 计算机 | 2 | 52237 | 0 | 1 | 0.9977 | 屏的分辨率最高1440*900。字体小但很细腻。有点累眼。调到1280*768后,字体等不细腻了。 |
| 计算机 | 3 | 51816 | 0 | 1 | 0.9977 | 有点重,但是挺时尚的。能有操作系统那就是太完美了,刚买完这款,T6600的那款也就4799了,感觉这款应该没有那款好! |
| 计算机 | 4 | 48765 | 1 | 0 | 0.9975 | 问题多.刚买回来光驱弹不出来,必须用针弄出来!无奈之下第二天就去了维修站拆机修了,但有事还是不灵,后来又发现待机无法唤醒!打了客服电话说要我刷主板!如拿他那修机器还拿不回来!明显主板有问题 |
| 计算机 | 5 | 52517 | 0 | 1 | 0.9956 | 完美支持vista,但是不习惯。装xp要刷bios!(很简单,没那么玄)!系统盘必须要带有ICH9驱动!只有开机有一下爆音,开始后完美使用,托盘区有小喇叭图标! |
| 酒店 | 1 | 62459 | 0 | 1 | 0.9970 | 普通的一间酒店,地理位置还算较方便,这个价格性价比还是不错的,酒店的服务有点欠缺,之前订的两间标准间,但是同事办理入住都变成单人间了,让两个男生住一间房,后来致电携程很快的妥善解决了!携程的服务质量还是非常赞的!如果只是出差办个事,简单住住这个酒店还是可以的。 |
| 酒店 | 2 | 59615 | 0 | 1 | 0.9970 | 房间蛮大很干净,除了前台左登记右登记,上来敲门再登记,然后还打电话来登记,其他可以满分。 |
| 酒店 | 3 | 56644 | 1 | 0 | 0.9958 | 1、环境相对较安静,房间设施和整体效果很一般;2、早餐可吃的选择性不好,感觉东西倒是丰富、但可吃的比较少;3、房门的隔音效果不好(好象是很多酒店的通病)。 |
| 酒店 | 4 | 59815 | 0 | 1 | 0.9955 | 不错的,我每次来都住这里,每次都不错 |
| 酒店 | 5 | 61053 | 0 | 1 | 0.9949 | 宜宾还有很多好的酒店,比如说叙府宾馆就不错,不知道为什么携程没有签这个酒店。 |


## 5. 缺失预测


| model_role | model_id | version_name | expected_count | prediction_count | missing_count |
| --- | --- | --- | --- | --- | --- |
| A | 3 | bert_20261127T180800Z_bert_b0c95701 | 9405 | 9405 | 0 |
| B | 1 | tfidf_lr_20261126T181956Z_d5c1932d | 9405 | 9405 | 0 |


A、B 合计缺失记录：0 条。


## 6. 人工复核历史


本次范围内 0 条；全库 0 条。当前范围尚无人工复核记录，未生成虚构复核案例。


无记录。


## 7. 索引实验


状态：COMPLETED。

执行时间中位数：添加索引前 15.713 ms，添加后 26.759 ms。本次测量没有观察到更低耗时。

沿用当前统计信息和现有索引；每阶段预热一次，再重复测量。缓存、测量顺序和并发负载会影响耗时，本次结果不代表普遍加速。

范围：本次数据版本 / 集合，类别 手机，匹配 349 条，返回最多 50 条。

每阶段预热 1 次，记录 5 次；计划和各轮耗时完整保存于 index_experiment.json。

临时实验索引已回滚，现有索引保持原样。


```sql
SELECT review_id, original_label, LEFT(cleaned_text, 100) AS text_preview
        FROM efa_scope WHERE category_name = '手机'
        ORDER BY review_id LIMIT 50;
CREATE INDEX "efa_report_probe_6a05c6aff49d" ON public.reviews (data_version, dataset_split, category_id, review_id);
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
    "Actual Startup Time": 14.009,
    "Actual Total Time": 14.523,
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
        "Actual Startup Time": 14.007,
        "Actual Total Time": 14.502,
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
            "Actual Startup Time": 0.042,
            "Actual Total Time": 11.828,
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
                "Actual Startup Time": 0.025,
                "Actual Total Time": 0.029,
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
  "Planning Time": 1.031,
  "Triggers": [],
  "Execution Time": 14.697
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
    "Actual Startup Time": 25.881,
    "Actual Total Time": 26.646,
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
        "Actual Startup Time": 25.878,
        "Actual Total Time": 26.621,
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
            "Actual Startup Time": 0.06,
            "Actual Total Time": 22.977,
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
            "Actual Total Time": 0.001,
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
                "Actual Startup Time": 0.045,
                "Actual Total Time": 0.049,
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
  "Planning Time": 1.056,
  "Triggers": [],
  "Execution Time": 26.759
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

本次产物目录：reports/sql_analysis_runs/20261127T184602860712Z_3e00c7af

目录中保留实际执行 SQL、输入文件哈希、CSV、完整 JSON 和执行计划。验证集用于日常分析；测试集报告只用于最终评估，避免据此调参。
