-- 01_schema.sql
-- 执行位置：ecommerce_feedback_analytics 数据库
-- 情感标签约定：0 = 负向，1 = 正向

-- 将本次建表放在同一个事务中
BEGIN;


-- ==================================================
-- 1. 原始评论表：保存 CSV 中的原始记录
-- ==================================================
CREATE TABLE public.raw_reviews (
    raw_review_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- 来源文件名称，例如 online_shopping_10_cats.csv
    source_file TEXT NOT NULL,

    -- 文件内容的 SHA-256，由后续 Python 导入程序计算
    source_file_hash TEXT NOT NULL
        CHECK (source_file_hash ~ '^[0-9a-f]{64}$'),

    -- CSV 数据记录序号，从 1 开始，不包含表头
    source_row INTEGER NOT NULL
        CHECK (source_row >= 1),

    -- 分别对应 CSV 中的 cat、label、review
    raw_category TEXT,
    raw_label TEXT,
    raw_text TEXT,

    imported_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- 同一个文件中的同一条记录不能重复导入
    CONSTRAINT uq_raw_reviews_source
        UNIQUE (source_file_hash, source_row)
);


-- ==================================================
-- 2. 类别表：保存书籍、手机等类别
-- ==================================================
CREATE TABLE public.categories (
    category_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    category_name TEXT NOT NULL UNIQUE
        CHECK (btrim(category_name) <> '')
);


-- ==================================================
-- 3. 整理后的评论表：保存用于训练和评估的样本
-- ==================================================
CREATE TABLE public.reviews (
    review_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- 追溯这条样本来自哪条原始记录
    raw_review_id BIGINT NOT NULL
        REFERENCES public.raw_reviews (raw_review_id),

    -- 关联类别表
    category_id BIGINT NOT NULL
        REFERENCES public.categories (category_id),

    -- 数据集提供的原始标签，人工复核不覆盖它
    original_label SMALLINT NOT NULL
        CHECK (original_label IN (0, 1)),

    cleaned_text TEXT NOT NULL
        CHECK (btrim(cleaned_text) <> ''),

    -- 清洗文本的 SHA-256，由 Python 计算，用于识别重复文本
    text_hash TEXT NOT NULL
        CHECK (text_hash ~ '^[0-9a-f]{64}$'),

    -- 训练集、验证集、测试集
    dataset_split TEXT NOT NULL
        CHECK (dataset_split IN ('train', 'validation', 'test')),

    -- 标识清洗规则和数据划分的版本，例如 v1
    data_version TEXT NOT NULL
        CHECK (btrim(data_version) <> ''),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- 同一原始记录在同一数据版本中最多生成一个样本
    CONSTRAINT uq_reviews_source_version
        UNIQUE (raw_review_id, data_version)
);


-- ==================================================
-- 4. 模型版本表：记录模型及其训练配置
-- ==================================================
CREATE TABLE public.model_versions (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- 例如 tfidf_lr_v1
    version_name TEXT NOT NULL UNIQUE
        CHECK (btrim(version_name) <> ''),

    -- 例如 tfidf_logistic_regression
    algorithm TEXT NOT NULL,

    -- 使用 JSON 保存模型参数
    hyperparameters JSONB NOT NULL DEFAULT '{}'::jsonb,

    -- 训练时使用的数据版本
    data_version TEXT NOT NULL,

    -- 模型文件相对于项目根目录的位置
    -- 例如 models/tfidf_lr_v1.joblib
    model_path TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- ==================================================
-- 5. 预测结果表：一个模型对一条评论的一次预测结果
-- ==================================================
CREATE TABLE public.predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_id BIGINT NOT NULL
        REFERENCES public.model_versions (model_id),

    review_id BIGINT NOT NULL
        REFERENCES public.reviews (review_id),

    predicted_label SMALLINT NOT NULL
        CHECK (predicted_label IN (0, 1)),

    -- 模型认为评论属于“正向”的概率
    positive_probability DOUBLE PRECISION NOT NULL
        CHECK (
            positive_probability >= 0
            AND positive_probability <= 1
        ),

    predicted_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- 一个模型版本对一条评论只保存一份预测
    CONSTRAINT uq_predictions_model_review
        UNIQUE (model_id, review_id)
);


-- ==================================================
-- 6. 人工复核表：保留每一次人工判断的历史
-- ==================================================
CREATE TABLE public.annotations (
    annotation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    review_id BIGINT NOT NULL
        REFERENCES public.reviews (review_id),

    -- 人工复核后认为正确的标签
    reviewed_label SMALLINT NOT NULL
        CHECK (reviewed_label IN (0, 1)),

    reason TEXT NOT NULL
        CHECK (btrim(reason) <> ''),

    -- 复核人员名称或标识
    annotator TEXT NOT NULL
        CHECK (btrim(annotator) <> ''),

    annotated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- 全部成功后提交
COMMIT;