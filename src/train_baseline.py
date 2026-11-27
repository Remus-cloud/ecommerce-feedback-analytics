import argparse
import hashlib
import json
import platform
import uuid
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from psycopg.types.json import Jsonb
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from import_data import ROOT, connect_db
from prepare_data import hash_text, normalize_text


# 来自你第六步的运行结果。
DEFAULT_DATA_VERSION = "reviews_v1_ba7e1292dcabb5e3"

SEED = 42
C_VALUES = [0.5, 1.0, 2.0]

TFIDF_PARAMS = {
    "analyzer": "char",
    "ngram_range": (1, 3),
    "min_df": 3,
    "max_features": 100_000,
    "sublinear_tf": True,
    "lowercase": False,
}


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_json(path, content):
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_reviews(conn, data_version, split):
    """只读取指定数据版本和集合中的样本。"""
    records = conn.execute("""
        SELECT
            r.review_id,
            c.category_name,
            r.original_label,
            r.cleaned_text,
            r.text_hash
        FROM public.reviews AS r
        JOIN public.categories AS c
            ON c.category_id = r.category_id
        WHERE r.data_version = %s
          AND r.dataset_split = %s
        ORDER BY r.review_id
    """, (data_version, split)).fetchall()

    frame = pd.DataFrame(records, columns=[
        "review_id",
        "category_name",
        "original_label",
        "cleaned_text",
        "text_hash",
    ])

    if frame.empty:
        raise RuntimeError(
            f"没有找到数据：版本={data_version}，集合={split}"
        )

    # 避免文本被修改后，仍沿用旧的文本哈希。
    actual_hashes = frame["cleaned_text"].map(hash_text)
    if not actual_hashes.eq(frame["text_hash"]).all():
        raise RuntimeError("评论文本与保存的哈希不一致，请检查数据。")

    return frame


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("classifier", classifier),
    ])


def macro_f1(y_true, y_pred):
    return float(f1_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average="macro",
        zero_division=0,
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-version",
        default=DEFAULT_DATA_VERSION,
    )
    args = parser.parse_args()

    data_version = args.data_version
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    model_dir = ROOT / "models" / run_id
    model_dir.mkdir(parents=True, exist_ok=False)

    with connect_db() as conn:
        # 训练期间不保持一个长时间未提交的查询事务。
        conn.autocommit = True

        # 只检查划分结构，不读取测试集评论和标签。
        leakage = conn.execute("""
            SELECT text_hash
            FROM public.reviews
            WHERE data_version = %s
            GROUP BY text_hash
            HAVING COUNT(DISTINCT dataset_split) > 1
            LIMIT 1
        """, (data_version,)).fetchone()

        if leakage:
            raise RuntimeError("发现相同文本跨集合，请先修复数据划分。")

        train = load_reviews(conn, data_version, "train")
        validation = load_reviews(conn, data_version, "validation")

        if set(train["original_label"]) != {0, 1}:
            raise RuntimeError("训练集必须同时包含 0、1 两种标签。")

        x_train = train["cleaned_text"]
        y_train = train["original_label"]
        x_validation = validation["cleaned_text"]
        y_validation = validation["original_label"]

        print(f"数据版本：{data_version}")
        print(f"训练集：{len(train)} 条")
        print(f"验证集：{len(validation)} 条")

        candidates = []
        best_model = None
        best_c = None
        best_score = -1.0

        for c_value in C_VALUES:
            print(f"\n正在训练逻辑回归，C={c_value} ...", flush=True)

            pipeline = make_pipeline(LogisticRegression(
                C=c_value,
                solver="liblinear",
                max_iter=1000,
                random_state=SEED,
            ))

            # 未收敛时停止，避免把未完成训练的结果当作正常结果。
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)

                # TF-IDF 和分类器都只在训练集上拟合。
                pipeline.fit(x_train, y_train)

            validation_prediction = pipeline.predict(x_validation)
            score = macro_f1(y_validation, validation_prediction)

            candidates.append({
                "C": c_value,
                "validation_macro_f1": score,
            })

            print(f"验证集 Macro-F1：{score:.4f}")

            if score > best_score:
                best_model = pipeline
                best_c = c_value
                best_score = score

        print("\n正在训练多数类对照模型 ...", flush=True)

        dummy_model = make_pipeline(
            DummyClassifier(strategy="most_frequent")
        )
        dummy_model.fit(x_train, y_train)

        dummy_score = macro_f1(
            y_validation,
            dummy_model.predict(x_validation),
        )

        print(f"选中的 C：{best_c}")
        print(f"逻辑回归验证集 Macro-F1：{best_score:.4f}")
        print(f"多数类对照验证集 Macro-F1：{dummy_score:.4f}")

        model_specs = [
            (
                "tfidf_lr",
                "tfidf_logistic_regression",
                best_model,
                {
                    "C": best_c,
                    "solver": "liblinear",
                    "max_iter": 1000,
                    "random_state": SEED,
                },
            ),
            (
                "majority",
                "majority_dummy",
                dummy_model,
                {"strategy": "most_frequent"},
            ),
        ]

        demo_texts = [
            normalize_text("质量很好，物流也很快。"),
            normalize_text("太失望了，收到就坏了。"),
        ]

        saved_models = []

        for key, algorithm, model, classifier_params in model_specs:
            version_name = f"{key}_{run_id}"
            model_path = model_dir / f"{key}.joblib"

            # 保存完整 Pipeline：向量化器和分类器一起保存。
            joblib.dump(model, model_path, compress=3)

            # 立即重新加载，核对保存前后的预测。
            restored = joblib.load(model_path)

            np.testing.assert_array_equal(
                model.predict(demo_texts),
                restored.predict(demo_texts),
            )
            np.testing.assert_allclose(
                model.predict_proba(demo_texts),
                restored.predict_proba(demo_texts),
            )

            digest = file_sha256(model_path)

            params = {
                "tfidf": TFIDF_PARAMS,
                "classifier": classifier_params,
                "fit_split": "train",
                "selection_split": "validation",
                "normalization": "NFKC_and_whitespace",
                "sklearn_version": sklearn.__version__,
                "numpy_version": np.__version__,
                "python_version": platform.python_version(),
                "file_sha256": digest,
            }

            saved_models.append({
                "key": key,
                "algorithm": algorithm,
                "version_name": version_name,
                "model_path": model_path.relative_to(ROOT).as_posix(),
                "file_sha256": digest,
                "hyperparameters": params,
            })

            if key == "tfidf_lr":
                print("\n重新加载后的新评论预测：")
                for text, label in zip(
                    demo_texts, restored.predict(demo_texts)
                ):
                    print(
                        f"{text} -> "
                        f"{'正向' if int(label) == 1 else '负向'}"
                    )

        # 两个模型版本一起登记；失败则本次登记整体回滚。
        with conn.transaction():
            for item in saved_models:
                model_id = conn.execute("""
                    INSERT INTO public.model_versions (
                        version_name,
                        algorithm,
                        hyperparameters,
                        data_version,
                        model_path
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING model_id
                """, (
                    item["version_name"],
                    item["algorithm"],
                    Jsonb(item["hyperparameters"]),
                    data_version,
                    item["model_path"],
                )).fetchone()[0]

                item["model_id"] = model_id

    manifest = {
        "run_id": run_id,
        "data_version": data_version,
        "train_count": len(train),
        "validation_count": len(validation),
        "selection_metric": "validation_macro_f1",
        "candidates": candidates,
        "selected_C": best_c,
        "models": saved_models,
    }

    # 每次训练保留自己的清单，另外更新“最近一次训练”的入口。
    save_json(model_dir / "manifest.json", manifest)
    save_json(ROOT / "models" / "latest_baseline_run.json", manifest)

    report_dir = ROOT / "reports" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(candidates).to_csv(
        report_dir / "parameter_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n训练、模型保存和重新加载检查完成。")
    print(f"模型目录：{model_dir}")
    print(f"参数比较报告：{report_dir / 'parameter_selection.csv'}")


if __name__ == "__main__":
    main()