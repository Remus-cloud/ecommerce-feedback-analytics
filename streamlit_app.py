import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import psycopg
import sklearn
import streamlit as st
from dotenv import load_dotenv
from src.annotation_service import save_annotation as write_annotation
from src.model_runtime import artifact_stamp, load_registered_model


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="电商评论分析",
    page_icon=":material/analytics:",
    layout="wide",
)

st.title("电商评论分析")
st.caption("查看数据、检索评论、体验情感预测，并保留人工复核历史。")

PASSWORD = os.environ.get("PGPASSWORD", "")

if not PASSWORD:
    PASSWORD = st.sidebar.text_input(
        "项目数据库密码",
        type="password",
    )

if not PASSWORD:
    st.info("请在侧栏输入 ecommerce_app 的数据库密码。")
    st.stop()


def connect(password):
    return psycopg.connect(
        host="127.0.0.1",
        port=5432,
        dbname="ecommerce_feedback_analytics",
        user="ecommerce_app",
        password=password,
        connect_timeout=10,
    )


@st.cache_data(ttl=30, max_entries=64, show_spinner=False)
def cached_query(sql, params, password):
    """缓存查询结果，不共享数据库连接。"""
    with connect(password) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            columns = [column.name for column in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=columns)


def q(sql, params=()):
    try:
        return cached_query(sql, params, PASSWORD)
    except psycopg.Error as exc:
        st.error(
            "数据库查询失败。请检查 PostgreSQL 服务、连接配置和表结构。"
        )
        st.caption(f"错误类型：{type(exc).__name__}")
        st.stop()


DISPLAY_NAMES = {
    "review_id": "评论 ID",
    "category_name": "类别",
    "original_label": "原始标签",
    "predicted_label": "预测标签",
    "positive_probability": "正向概率",
    "cleaned_text": "评论内容",
    "dataset_split": "数据集合",
    "sample_count": "样本数",
    "positive_count": "正向数量",
    "negative_count": "负向数量",
    "version_name": "模型版本",
    "expected_count": "应预测数量",
    "prediction_count": "已有预测数量",
    "accuracy": "准确率",
    "precision_positive": "正向精确率",
    "recall_positive": "正向召回率",
    "macro_f1": "Macro-F1",
    "reviewed_label": "复核标签",
    "annotator": "复核人",
    "reason": "复核原因",
    "annotated_at": "复核时间",
    "annotation_id": "复核记录 ID",
}


def show(frame, description):
    st.dataframe(
        frame.rename(columns=DISPLAY_NAMES),
        hide_index=True,
        width="stretch",
        alt=description,
    )


def normalize_text(text):
    # 与 prepare_data.py 保持相同的规范化规则。
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(max_entries=4, show_spinner=False)
def load_model(path_text, params, algorithm, stamp):
    """Cache only verified model artifacts; metadata changes invalidate this entry."""
    return load_registered_model(Path(path_text), params, algorithm)


def predict_one(model_info, text):
    path = (ROOT / model_info["model_path"]).resolve()
    model_root = (ROOT / "models").resolve()

    if not path.is_relative_to(model_root):
        raise ValueError("模型文件必须位于项目 models 目录内。")

    params = model_info["hyperparameters"]
    pipeline = load_model(
        str(path), params, model_info["algorithm"], artifact_stamp(path)
    )

    cleaned = normalize_text(text)
    if not cleaned:
        raise ValueError("请输入非空评论。")

    label = int(pipeline.predict([cleaned])[0])
    positive_column = list(pipeline.classes_).index(1)
    probability = float(
        pipeline.predict_proba([cleaned])[0, positive_column]
    )

    return label, probability


def open_review(review_id):
    """按钮回调：切换功能区，同时携带评论 ID。"""
    st.session_state["review_id"] = int(review_id)
    st.session_state["page"] = "人工复核"


def save_annotation(review_id, data_version, label, reason, annotator):
    with connect(PASSWORD) as conn:
        return write_annotation(conn, review_id, data_version, label, reason, annotator)


# ==================================================
# 公共筛选与导航
# ==================================================

if st.sidebar.button("刷新数据库结果"):
    cached_query.clear()

versions = q("""
    SELECT data_version
    FROM public.reviews
    GROUP BY data_version
    ORDER BY MAX(created_at) DESC
""")

if versions.empty:
    st.info("数据库中尚无整理后的评论，请先完成第六步。")
    st.stop()

version = st.sidebar.selectbox(
    "数据版本",
    versions["data_version"].tolist(),
)

models = q("""
    SELECT
        model_id,
        version_name,
        algorithm,
        model_path,
        hyperparameters
    FROM public.model_versions
    WHERE data_version = %s
    ORDER BY
        (algorithm = 'bert_sequence_classifier') DESC,
        (algorithm = 'tfidf_logistic_regression') DESC,
        created_at DESC,
        model_id DESC
""", (version,))

if models.empty:
    st.info("当前数据版本还没有模型，请先完成第七步。")
    st.stop()

model_names = dict(zip(models["model_id"], models["version_name"]))

model_id = int(st.sidebar.selectbox(
    "当前模型",
    [int(value) for value in models["model_id"]],
    format_func=lambda value: model_names[value],
    key=f"model_{version}",
))

model_info = (
    models.loc[models["model_id"].eq(model_id)]
    .iloc[0]
    .to_dict()
)

st.sidebar.caption("标签约定：0＝负向，1＝正向。")

page = st.segmented_control(
    "功能",
    ["数据概览", "评论检索", "单条预测", "模型评估", "人工复核"],
    default="数据概览",
    required=True,
    key="page",
)


# ==================================================
# 数据概览
# ==================================================

if page == "数据概览":
    distribution = q("""
        SELECT
            dataset_split,
            COUNT(*) AS sample_count
        FROM public.reviews
        WHERE data_version = %s
        GROUP BY dataset_split
        ORDER BY dataset_split
    """, (version,))

    counts = dict(zip(
        distribution["dataset_split"],
        distribution["sample_count"],
    ))

    with st.container(horizontal=True):
        st.metric("整理后评论", f"{sum(counts.values()):,}", border=True)
        st.metric("训练集", f"{counts.get('train', 0):,}", border=True)
        st.metric("验证集", f"{counts.get('validation', 0):,}", border=True)
        st.metric("测试集", f"{counts.get('test', 0):,}", border=True)

    categories = q("""
        SELECT
            c.category_name,
            COUNT(*) AS sample_count,
            COUNT(*) FILTER (WHERE r.original_label = 1)
                AS positive_count,
            COUNT(*) FILTER (WHERE r.original_label = 0)
                AS negative_count
        FROM public.reviews AS r
        JOIN public.categories AS c
            ON c.category_id = r.category_id
        WHERE r.data_version = %s
        GROUP BY c.category_name
        ORDER BY sample_count DESC
    """, (version,))

    st.subheader("类别与标签分布")
    chart = categories.rename(columns=DISPLAY_NAMES)
    st.bar_chart(
        chart,
        x="类别",
        y=["正向数量", "负向数量"],
        stack=True,
        alt="各类别正向和负向评论数量",
    )
    show(categories, "各类别样本和标签数量")
    st.caption("这里展示的是语料样本分布，不代表真实市场好评率。")

    st.subheader("清洗记录")
    report_path = (
        ROOT / "reports" / f"cleaning_summary_{version}.json"
    )

    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))

        if report.get("data_version") == version:
            st.caption(
                f"来源：清洗报告。原始 {report['raw_rows']:,} 条，"
                f"保留 {report['kept_rows']:,} 条，"
                f"排除 {report['excluded_rows']:,} 条。"
            )
            reasons = pd.DataFrame(
                list(report["results"].items()),
                columns=["处理结果", "记录数"],
            )
            show(reasons, "清洗结果和排除原因")
        else:
            st.warning("清洗报告的数据版本与当前选择不一致。")
    else:
        st.info("没有找到当前版本的清洗汇总报告。")


# ==================================================
# 评论检索：SQL 筛选和分页
# ==================================================

elif page == "评论检索":
    categories = q("""
        SELECT DISTINCT c.category_name
        FROM public.reviews AS r
        JOIN public.categories AS c
            ON c.category_id = r.category_id
        WHERE r.data_version = %s
        ORDER BY c.category_name
    """, (version,))

    col1, col2, col3 = st.columns(3)

    with col1:
        split = st.selectbox(
            "数据集合", ["validation", "train", "test"]
        )
    with col2:
        category = st.selectbox(
            "类别", ["全部"] + categories["category_name"].tolist()
        )
    with col3:
        label_filter = st.selectbox(
            "原始标签", ["全部", "正向", "负向"]
        )

    keyword = st.text_input("评论关键词", max_chars=100).strip()

    conditions = [
        "r.data_version = %s",
        "r.dataset_split = %s",
    ]
    values = [version, split]

    if category != "全部":
        conditions.append("c.category_name = %s")
        values.append(category)

    if label_filter != "全部":
        conditions.append("r.original_label = %s")
        values.append(1 if label_filter == "正向" else 0)

    if keyword:
        # 按普通文本查找，不把 % 或 _ 当作通配符。
        conditions.append(
            "strpos(lower(r.cleaned_text), lower(%s)) > 0"
        )
        values.append(keyword)

    where_sql = " AND ".join(conditions)

    total = int(q(f"""
        SELECT COUNT(*) AS n
        FROM public.reviews AS r
        JOIN public.categories AS c
            ON c.category_id = r.category_id
        WHERE {where_sql}
    """, tuple(values)).iloc[0]["n"])

    if total == 0:
        st.info("没有符合条件的评论。")
    else:
        page_size = 20
        max_page = math.ceil(total / page_size)

        # 筛选条件变化后，使用新的页码状态，从第一页开始。
        filter_key = hashlib.sha256(
            json.dumps(values, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        page_number = int(st.number_input(
            "页码",
            min_value=1,
            max_value=max_page,
            value=1,
            step=1,
            key=f"search_page_{filter_key}",
        ))

        rows = q(f"""
            SELECT
                r.review_id,
                c.category_name,
                r.original_label,
                p.predicted_label,
                p.positive_probability,
                r.cleaned_text
            FROM public.reviews AS r
            JOIN public.categories AS c
                ON c.category_id = r.category_id
            LEFT JOIN public.predictions AS p
                ON p.review_id = r.review_id
               AND p.model_id = %s
            WHERE {where_sql}
            ORDER BY r.review_id
            LIMIT %s OFFSET %s
        """, (
            model_id,
            *values,
            page_size,
            (page_number - 1) * page_size,
        ))

        st.caption(
            f"共 {total:,} 条，第 {page_number}/{max_page} 页。"
            "预测列为空表示当前模型尚无该评论的已保存预测。"
        )
        show(rows, "评论搜索结果和当前模型预测")

        selected_id = st.selectbox(
            "选择本页评论查看详情",
            [int(value) for value in rows["review_id"]],
        )

        selected = rows.loc[
            rows["review_id"].eq(selected_id)
        ].iloc[0]

        st.text(selected["cleaned_text"])

        st.button(
            "查看复核页面",
            on_click=open_review,
            args=(selected_id,),
        )


# ==================================================
# 单条预测：加载现有模型，不重新训练
# ==================================================

elif page == "单条预测":
    st.caption(f"使用模型：{model_info['version_name']}")
    if model_info["algorithm"] == "bert_sequence_classifier":
        max_tokens = model_info["hyperparameters"]["max_length"]
        st.caption(f"BERT 最长输入为 {max_tokens} 个 token（含特殊标记），超出部分会截断。")

    with st.form("single_prediction"):
        text = st.text_area(
            "输入中文评论",
            placeholder="例如：质量很好，物流也很快。",
            max_chars=10000,
            height=150,
        )
        submitted = st.form_submit_button("预测情感", type="primary")

    if submitted:
        try:
            with st.spinner("正在预测…"):
                label, probability = predict_one(
                    model_info, text or ""
                )

            with st.container(horizontal=True):
                st.metric(
                    "预测情感",
                    "正向" if label == 1 else "负向",
                    border=True,
                )
                st.metric(
                    "正向概率",
                    f"{probability:.2%}",
                    border=True,
                )

            st.caption(
                "这是对输入文本的即时预测；"
                "正向概率表示模型对标签 1 的概率估计。"
            )
        except Exception as exc:
            st.error(f"预测未完成：{exc}")

# ==================================================
# 模型评估：固定版本、固定集合、检查预测覆盖
# ==================================================

elif page == "模型评估":
    split = st.segmented_control(
        "评估集合",
        ["validation", "test"],
        default="validation",
        required=True,
    )

    coverage = q("""
        SELECT
            m.model_id,
            m.version_name,
            (
                SELECT COUNT(*)
                FROM public.reviews AS r
                WHERE r.data_version = m.data_version
                  AND r.dataset_split = %s
            ) AS expected_count,
            (
                SELECT COUNT(*)
                FROM public.predictions AS p
                JOIN public.reviews AS r
                    ON r.review_id = p.review_id
                WHERE p.model_id = m.model_id
                  AND r.data_version = m.data_version
                  AND r.dataset_split = %s
            ) AS prediction_count
        FROM public.model_versions AS m
        WHERE m.data_version = %s
        ORDER BY m.model_id
    """, (split, split, version))

    st.subheader("预测覆盖检查")
    show(coverage, "各模型预测数量和应预测数量")

    complete = coverage.loc[
        coverage["expected_count"].gt(0)
        & coverage["prediction_count"].eq(coverage["expected_count"])
    ]

    complete_ids = [int(value) for value in complete["model_id"]]

    if len(complete) < len(coverage):
        st.warning("预测不完整的模型暂不参与指标比较，请先运行评估脚本。")

    if not complete_ids:
        st.info("当前集合还没有预测齐全的模型。")
        st.stop()

    metrics = q("""
        WITH cm AS (
            SELECT
                m.model_id,
                m.version_name,
                c.category_name,
                GROUPING(c.category_name) AS is_total,
                COUNT(*) AS sample_count,
                COUNT(*) FILTER (
                    WHERE r.original_label = 0
                      AND p.predicted_label = 0
                ) AS tn,
                COUNT(*) FILTER (
                    WHERE r.original_label = 0
                      AND p.predicted_label = 1
                ) AS fp,
                COUNT(*) FILTER (
                    WHERE r.original_label = 1
                      AND p.predicted_label = 0
                ) AS fn,
                COUNT(*) FILTER (
                    WHERE r.original_label = 1
                      AND p.predicted_label = 1
                ) AS tp
            FROM public.reviews AS r
            JOIN public.categories AS c
                ON c.category_id = r.category_id
            JOIN public.predictions AS p
                ON p.review_id = r.review_id
            JOIN public.model_versions AS m
                ON m.model_id = p.model_id
               AND m.data_version = r.data_version
            WHERE r.data_version = %s
              AND r.dataset_split = %s
              AND m.model_id = ANY(%s)
            GROUP BY GROUPING SETS (
                (m.model_id, m.version_name, c.category_name),
                (m.model_id, m.version_name)
            )
        )
        SELECT
            *,
            (tp + tn)::numeric / NULLIF(sample_count, 0)
                AS accuracy,
            COALESCE(tp::numeric / NULLIF(tp + fp, 0), 0)
                AS precision_positive,
            COALESCE(tp::numeric / NULLIF(tp + fn, 0), 0)
                AS recall_positive,
            (
                COALESCE(2.0 * tp / NULLIF(2 * tp + fp + fn, 0), 0)
                +
                COALESCE(2.0 * tn / NULLIF(2 * tn + fp + fn, 0), 0)
            ) / 2.0 AS macro_f1
        FROM cm
        ORDER BY model_id, is_total DESC, category_name
    """, (version, split, complete_ids))

    score_columns = [
        "accuracy",
        "precision_positive",
        "recall_positive",
        "macro_f1",
    ]
    metrics[score_columns] = metrics[score_columns].astype(float)

    overall = metrics.loc[metrics["is_total"].eq(1)]

    st.subheader("同一批样本上的模型比较")
    show(
        overall[["version_name", "sample_count", *score_columns]],
        "各模型在同一评估集合上的总体指标",
    )

    st.bar_chart(
        overall.rename(columns=DISPLAY_NAMES),
        x="模型版本",
        y="Macro-F1",
        alt="各模型的总体 Macro-F1 对比",
    )

    current = metrics.loc[metrics["model_id"].eq(model_id)]
    current_total = current.loc[current["is_total"].eq(1)]

    if not current_total.empty:
        row = current_total.iloc[0]

        st.subheader("当前模型的混淆矩阵")
        matrix = pd.DataFrame(
            [
                [int(row["tn"]), int(row["fp"])],
                [int(row["fn"]), int(row["tp"])],
            ],
            index=["原标签：负向", "原标签：正向"],
            columns=["预测：负向", "预测：正向"],
        )
        st.dataframe(matrix, alt="当前模型的二分类混淆矩阵")

        st.subheader("当前模型的分类别表现")
        show(
            current.loc[
                current["is_total"].eq(0),
                ["category_name", "sample_count", *score_columns],
            ],
            "当前模型的分类别评估指标",
        )
    else:
        st.info("侧栏选择的模型尚未完成当前集合的预测。")

    st.caption("评估参照原始标签；人工复核历史不会直接改写这些指标。")


# ==================================================
# 人工复核：候选列表、提交、历史查询
# ==================================================

elif page == "人工复核":
    st.caption(
        "日常复核使用训练集和验证集。测试集保留用于最终评估。"
    )

    candidates = q("""
        SELECT
            r.review_id,
            c.category_name,
            r.original_label,
            p.predicted_label,
            p.positive_probability,
            r.cleaned_text
        FROM public.reviews AS r
        JOIN public.categories AS c
            ON c.category_id = r.category_id
        JOIN public.predictions AS p
            ON p.review_id = r.review_id
           AND p.model_id = %s
        WHERE r.data_version = %s
          AND r.dataset_split = 'validation'
          AND p.predicted_label <> r.original_label
          AND NOT EXISTS (
              SELECT 1
              FROM public.annotations AS a
              WHERE a.review_id = r.review_id
          )
        ORDER BY
            CASE
                WHEN p.predicted_label = 1
                    THEN p.positive_probability
                ELSE 1 - p.positive_probability
            END DESC,
            r.review_id
        LIMIT 20
    """, (model_id, version))

    st.subheader("优先复核的分歧评论")

    if candidates.empty:
        st.info("当前没有未复核的验证集分歧候选，也可以直接输入评论 ID。")
    else:
        show(candidates, "优先复核的二十条分歧评论")

        candidate_id = st.selectbox(
            "选择候选评论",
            [int(value) for value in candidates["review_id"]],
        )

        st.button(
            "打开该评论",
            on_click=open_review,
            args=(candidate_id,),
        )

    review_id = st.number_input(
        "待查看的评论 ID",
        min_value=1,
        value=None,
        step=1,
        key="review_id",
    )

    if review_id is None:
        st.info("从候选列表打开一条评论，或输入检索页面中的评论 ID。")
        st.stop()

    review_id = int(review_id)

    detail = q("""
        SELECT
            r.review_id,
            c.category_name,
            r.dataset_split,
            r.original_label,
            p.predicted_label,
            p.positive_probability,
            r.cleaned_text
        FROM public.reviews AS r
        JOIN public.categories AS c
            ON c.category_id = r.category_id
        LEFT JOIN public.predictions AS p
            ON p.review_id = r.review_id
           AND p.model_id = %s
        WHERE r.review_id = %s
          AND r.data_version = %s
    """, (model_id, review_id, version))

    if detail.empty:
        st.info("当前数据版本中不存在这个评论 ID。")
        st.stop()

    row = detail.iloc[0]

    st.subheader(f"评论 {review_id}")
    st.text(row["cleaned_text"])
    show(
        detail.drop(columns=["cleaned_text"]),
        "当前评论的类别、原标签和模型预测",
    )

    if row["dataset_split"] != "test":
        with st.form(f"annotation_{review_id}"):
            label = st.selectbox(
                "人工判断",
                [0, 1],
                index=None,
                placeholder="阅读评论后选择",
                format_func=lambda value: "正向" if value == 1 else "负向",
            )
            reason = st.text_area("判断原因", max_chars=2000)
            annotator = st.text_input("复核人", max_chars=80)
            submitted = st.form_submit_button(
                "保存复核记录",
                type="primary",
            )

        if submitted:
            try:
                annotation_id, created = save_annotation(
                    review_id,
                    version,
                    label,
                    reason,
                    annotator,
                )
            except ValueError as exc:
                st.error(str(exc))
            except psycopg.Error as exc:
                st.error(
                    f"复核提交失败，事务已回滚。"
                    f"错误类型：{type(exc).__name__}"
                )
            else:
                cached_query.clear()
                if created:
                    st.success(f"已保存复核记录 {annotation_id}。")
                else:
                    st.info(
                        f"与最近一条记录完全相同，"
                        f"已保留原记录 {annotation_id}。"
                    )
    else:
        st.info("这条评论属于测试集，当前页面仅提供查看。")

    st.subheader("复核历史")

    history = q("""
        SELECT
            annotation_id,
            reviewed_label,
            annotator,
            reason,
            annotated_at
        FROM public.annotations
        WHERE review_id = %s
        ORDER BY annotated_at DESC, annotation_id DESC
        LIMIT 100
    """, (review_id,))

    if history.empty:
        st.info("这条评论暂时没有人工复核记录。")
    else:
        show(history, "当前评论最近一百条人工复核记录")