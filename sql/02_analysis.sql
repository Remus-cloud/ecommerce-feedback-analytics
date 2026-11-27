-- ==================================================
-- 0. 统一分析范围
-- A：TF-IDF + 逻辑回归
-- B：多数类对照模型
-- ==================================================

-- 刷新小表统计信息，避免模型关联的行数被严重低估。
ANALYZE public.model_versions;
ANALYZE public.annotations;

CREATE OR REPLACE TEMP VIEW efa_config AS
SELECT
    'reviews_v1_ba7e1292dcabb5e3'::text AS data_version,
    'validation'::text AS dataset_split,
    'tfidf_lr_20261126T181956Z_d5c1932d'::text AS model_a,
    'majority_20261126T181956Z_d5c1932d'::text AS model_b;


-- 找到指定的两个模型。
CREATE OR REPLACE TEMP VIEW efa_models AS
SELECT
    wanted.model_role,
    m.model_id,
    m.version_name,
    m.data_version
FROM efa_config AS cfg
CROSS JOIN LATERAL (
    VALUES
        ('A', cfg.model_a),
        ('B', cfg.model_b)
) AS wanted(model_role, version_name)
JOIN public.model_versions AS m
    ON m.version_name = wanted.version_name
   AND m.data_version = cfg.data_version;


-- 本次分析使用的评论集合。
CREATE OR REPLACE TEMP VIEW efa_scope AS
SELECT
    r.review_id,
    r.category_id,
    c.category_name,
    r.original_label,
    r.cleaned_text,
    r.text_hash,
    r.data_version,
    r.dataset_split
FROM public.reviews AS r
JOIN public.categories AS c
    ON c.category_id = r.category_id
CROSS JOIN efa_config AS cfg
WHERE r.data_version = cfg.data_version
  AND r.dataset_split = cfg.dataset_split;


-- 将评论、模型和预测关联起来。
CREATE OR REPLACE TEMP VIEW efa_predictions AS
SELECT
    m.model_role,
    m.model_id,
    m.version_name,
    r.*,
    p.predicted_label,
    p.positive_probability
FROM efa_models AS m
JOIN public.predictions AS p
    ON p.model_id = m.model_id
JOIN efa_scope AS r
    ON r.review_id = p.review_id;


-- 先检查模型是否找对、预测是否齐全。
SELECT
    m.model_role,
    m.model_id,
    m.version_name,
    scope.expected_count,
    COUNT(p.review_id) AS prediction_count,
    scope.expected_count - COUNT(p.review_id) AS missing_count
FROM efa_models AS m
CROSS JOIN (
    SELECT COUNT(*) AS expected_count
    FROM efa_scope
) AS scope
LEFT JOIN efa_predictions AS p
    ON p.model_id = m.model_id
   AND p.model_role = m.model_role
GROUP BY
    m.model_role,
    m.model_id,
    m.version_name,
    scope.expected_count
ORDER BY m.model_role;

-- ==================================================
-- 1. 各类别的样本数量、正负标签分布
-- 当前范围：指定数据版本的验证集
-- ==================================================

SELECT
    category_name,
    COUNT(*) AS sample_count,
    SUM(CASE WHEN original_label = 1 THEN 1 ELSE 0 END)
        AS positive_count,
    SUM(CASE WHEN original_label = 0 THEN 1 ELSE 0 END)
        AS negative_count,
    ROUND(
        100.0
        * SUM(CASE WHEN original_label = 1 THEN 1 ELSE 0 END)
        / COUNT(*),
        2
    ) AS positive_percentage
FROM efa_scope
GROUP BY category_name
ORDER BY sample_count DESC, category_name;

-- ==================================================
-- 2. 总体及分类别混淆矩阵、评估指标
-- ==================================================

WITH cm AS (
    SELECT
        model_role,
        version_name,
        category_id,
        category_name,
        GROUPING(category_id) AS is_total,
        COUNT(*) AS sample_count,

        SUM(CASE
            WHEN original_label = 0 AND predicted_label = 0
            THEN 1 ELSE 0
        END) AS tn,

        SUM(CASE
            WHEN original_label = 0 AND predicted_label = 1
            THEN 1 ELSE 0
        END) AS fp,

        SUM(CASE
            WHEN original_label = 1 AND predicted_label = 0
            THEN 1 ELSE 0
        END) AS fn,

        SUM(CASE
            WHEN original_label = 1 AND predicted_label = 1
            THEN 1 ELSE 0
        END) AS tp

    FROM efa_predictions
    GROUP BY GROUPING SETS (
        (
            model_role,
            version_name,
            category_id,
            category_name
        ),
        (
            model_role,
            version_name
        )
    )
)

SELECT
    model_role,
    version_name,
    CASE
        WHEN is_total = 1 THEN '全部类别'
        ELSE category_name
    END AS category_name,
    sample_count,
    tn,
    fp,
    fn,
    tp,

    ROUND(
        (tp + tn)::numeric / NULLIF(sample_count, 0),
        6
    ) AS accuracy,

    ROUND(
        COALESCE(tp::numeric / NULLIF(tp + fp, 0), 0),
        6
    ) AS precision_positive,

    ROUND(
        COALESCE(tp::numeric / NULLIF(tp + fn, 0), 0),
        6
    ) AS recall_positive,

    ROUND(
        (
            COALESCE(
                2.0 * tp / NULLIF(2 * tp + fp + fn, 0),
                0
            )
            +
            COALESCE(
                2.0 * tn / NULLIF(2 * tn + fp + fn, 0),
                0
            )
        ) / 2.0,
        6
    ) AS macro_f1

FROM cm
ORDER BY model_role, is_total DESC, category_id;

-- ==================================================
-- 3. 同一批样本上的模型对比
-- ==================================================

WITH paired AS (
    SELECT
        r.review_id,
        r.original_label,
        a.predicted_label AS a_label,
        b.predicted_label AS b_label
    FROM efa_scope AS r
    JOIN efa_predictions AS a
        ON a.review_id = r.review_id
       AND a.model_role = 'A'
    JOIN efa_predictions AS b
        ON b.review_id = r.review_id
       AND b.model_role = 'B'
)

SELECT
    (SELECT COUNT(*) FROM efa_scope) AS scope_count,
    COUNT(*) AS paired_count,

    COUNT(CASE
        WHEN a_label = original_label
         AND b_label = original_label
        THEN 1
    END) AS both_correct,

    COUNT(CASE
        WHEN a_label = original_label
         AND b_label <> original_label
        THEN 1
    END) AS only_a_correct,

    COUNT(CASE
        WHEN a_label <> original_label
         AND b_label = original_label
        THEN 1
    END) AS only_b_correct,

    COUNT(CASE
        WHEN a_label <> original_label
         AND b_label <> original_label
        THEN 1
    END) AS both_wrong,

    COUNT(CASE
        WHEN a_label <> b_label
        THEN 1
    END) AS disagreement_count,

    ROUND(
        100.0
        * COUNT(CASE WHEN a_label = original_label THEN 1 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS a_accuracy_percentage,

    ROUND(
        100.0
        * COUNT(CASE WHEN b_label = original_label THEN 1 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS b_accuracy_percentage,

    ROUND(
        100.0
        * (
            COUNT(CASE WHEN a_label = original_label THEN 1 END)
            -
            COUNT(CASE WHEN b_label = original_label THEN 1 END)
        )
        / NULLIF(COUNT(*), 0),
        2
    ) AS accuracy_gain_percentage_points

FROM paired;

-- ==================================================
-- 4. 每个类别最多五条待复核样本
-- ==================================================

WITH disagreements AS (
    SELECT
        p.*,
        CASE
            WHEN p.predicted_label = 1
                THEN p.positive_probability
            ELSE 1 - p.positive_probability
        END AS predicted_confidence
    FROM efa_predictions AS p
    WHERE p.model_role = 'A'
      AND p.predicted_label <> p.original_label
      AND NOT EXISTS (
          SELECT 1
          FROM public.annotations AS a
          WHERE a.review_id = p.review_id
      )
),

ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY category_id
            ORDER BY predicted_confidence DESC, review_id
        ) AS review_rank
    FROM disagreements
)

SELECT
    category_name,
    review_rank,
    review_id,
    original_label,
    predicted_label,
    ROUND(predicted_confidence::numeric, 4)
        AS predicted_confidence,
    cleaned_text
FROM ranked
WHERE review_rank <= 5
ORDER BY category_name, review_rank;

-- ==================================================
-- 5. 查找缺少模型 A 或 B 预测的评论
-- ==================================================

SELECT
    m.version_name,
    r.review_id,
    r.category_name,
    r.cleaned_text
FROM efa_scope AS r
CROSS JOIN efa_models AS m
WHERE NOT EXISTS (
    SELECT 1
    FROM public.predictions AS p
    WHERE p.model_id = m.model_id
      AND p.review_id = r.review_id
)
ORDER BY m.model_role, r.review_id;

-- ==================================================
-- 6. 人工复核历史
-- ==================================================

WITH history AS (
    SELECT
        r.review_id,
        r.category_name,
        r.cleaned_text,
        r.original_label,

        a.annotation_id,
        a.reviewed_label,
        a.reason,
        a.annotator,
        a.annotated_at,

        COALESCE(
            LAG(a.reviewed_label) OVER (
                PARTITION BY r.review_id
                ORDER BY a.annotated_at, a.annotation_id
            ),
            r.original_label
        ) AS previous_label,

        ROW_NUMBER() OVER (
            PARTITION BY r.review_id
            ORDER BY a.annotated_at DESC, a.annotation_id DESC
        ) AS latest_rank

    FROM efa_scope AS r
    JOIN public.annotations AS a
        ON a.review_id = r.review_id
)

SELECT
    review_id,
    category_name,
    original_label,
    previous_label,
    reviewed_label,
    reviewed_label <> previous_label AS changed_from_previous,
    reviewed_label <> original_label AS differs_from_original,
    latest_rank = 1 AS is_latest_record,
    annotator,
    reason,
    annotated_at,
    cleaned_text
FROM history
ORDER BY review_id, annotated_at, annotation_id;