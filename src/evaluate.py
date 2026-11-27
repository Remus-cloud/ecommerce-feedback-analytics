import argparse
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from import_data import ROOT, connect_db
from train_baseline import load_reviews, save_json
from model_runtime import artifact_sha256, load_registered_model


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "sample_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_positive": float(precision_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )),
        "recall_positive": float(recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true,
            y_pred,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )
    parser.add_argument(
        "--manifest",
        default="models/latest_baseline_run.json",
    )
    parser.add_argument(
        "--sql-report", action="store_true",
        help="评估成功后自动汇总 SQL 分析、核对指标并保存索引实验",
    )
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest

    if not manifest_path.is_file():
        raise FileNotFoundError(
            "找不到训练清单，请先运行 train_baseline.py。"
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    data_version = manifest["data_version"]

    report_dir = (
        ROOT / "reports" / f"{manifest['run_id']}_{args.split}"
    )

    results: list[dict[str, Any]] = []

    with connect_db() as conn:
        conn.autocommit = True
        frame = load_reviews(conn, data_version, args.split)

        print(f"数据版本：{data_version}")
        print(f"评估集合：{args.split}")
        print(f"样本数量：{len(frame)}")

        for item in manifest["models"]:
            model_id = int(item["model_id"])

            # 核对文件清单与数据库中的模型登记信息。
            registered = conn.execute("""
                SELECT
                    version_name,
                    data_version,
                    model_path,
                    hyperparameters
                FROM public.model_versions
                WHERE model_id = %s
            """, (model_id,)).fetchone()

            if registered is None:
                raise RuntimeError(f"数据库中不存在模型 {model_id}。")

            version_name, db_version, db_path, params = registered

            if (
                version_name != item["version_name"]
                or db_version != data_version
                or db_path != item["model_path"]
            ):
                raise RuntimeError("模型清单与数据库登记信息不一致。")

            model_path = ROOT / db_path
            actual_digest = artifact_sha256(model_path)
            if actual_digest != item["file_sha256"] or actual_digest != params["file_sha256"]:
                raise RuntimeError("模型文件与登记的哈希不一致。")
            model = load_registered_model(model_path, params, item["algorithm"])
            probabilities = model.predict_proba(frame["cleaned_text"])
            predicted = model.classes_[probabilities.argmax(axis=1)]

            positive_column = list(model.classes_).index(1)
            positive_probability = probabilities[:, positive_column]

            output = frame.copy()
            output["predicted_label"] = predicted
            output["positive_probability"] = positive_probability

            context = {
                "model_id": model_id,
                "version_name": version_name,
                "data_version": data_version,
                "split": args.split,
            }

            overall = {
                **context,
                **calculate_metrics(
                    output["original_label"],
                    output["predicted_label"],
                ),
            }

            category_rows = []
            for category, group in output.groupby("category_name"):
                category_rows.append({
                    **context,
                    "category_name": category,
                    **calculate_metrics(
                        group["original_label"],
                        group["predicted_label"],
                    ),
                })

            prediction_rows = [
                (
                    model_id,
                    int(row.review_id),
                    int(row.predicted_label),
                    float(row.positive_probability),
                )
                for row in output.itertuples(index=False)
            ]

            # 插入和核对放在同一事务中。
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany("""
                        INSERT INTO public.predictions (
                            model_id,
                            review_id,
                            predicted_label,
                            positive_probability
                        )
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (model_id, review_id)
                        DO NOTHING
                    """, prediction_rows)

                    inserted = cur.rowcount

                    stored = cur.execute("""
                        SELECT
                            p.review_id,
                            p.predicted_label,
                            p.positive_probability
                        FROM public.predictions AS p
                        JOIN public.reviews AS r
                            ON r.review_id = p.review_id
                        WHERE p.model_id = %s
                          AND r.data_version = %s
                          AND r.dataset_split = %s
                        ORDER BY p.review_id
                    """, (
                        model_id,
                        data_version,
                        args.split,
                    )).fetchall()

                    # 如果已有记录与当前计算不同，停止并回滚。
                    if len(stored) != len(output):
                        raise RuntimeError("数据库预测记录数量不一致。")

                    np.testing.assert_array_equal(
                        [row[0] for row in stored],
                        output["review_id"].to_numpy(),
                    )
                    np.testing.assert_array_equal(
                        [row[1] for row in stored],
                        predicted,
                    )
                    np.testing.assert_allclose(
                        [row[2] for row in stored],
                        positive_probability,
                        rtol=1e-5 if item["algorithm"] == "bert_sequence_classifier" else 1e-10,
                        atol=1e-6 if item["algorithm"] == "bert_sequence_classifier" else 1e-12,
                    )

            results.append({
                "key": item["key"],
                "overall": overall,
                "categories": category_rows,
                "output": output,
                "context": context,
            })

            print(
                f"\n{version_name}\n"
                f"Accuracy={overall['accuracy']:.4f}，"
                f"Macro-F1={overall['macro_f1']:.4f}\n"
                f"本次新增预测：{inserted} 条；数据库核对通过。"
            )

    # 所有数据库操作成功后，输出评估报告。
    report_dir.mkdir(parents=True, exist_ok=True)

    for result in results:
        key = result["key"]
        overall = result["overall"]

        summary = {
            **overall,
            "confusion_matrix": [
                [overall["tn"], overall["fp"]],
                [overall["fn"], overall["tp"]],
            ],
            "confusion_matrix_order": {
                "rows_actual": [0, 1],
                "columns_predicted": [0, 1],
            },
        }

        save_json(
            report_dir / f"{key}_metrics.json",
            summary,
        )

        pd.DataFrame(result["categories"]).to_csv(
            report_dir / f"{key}_by_category.csv",
            index=False,
            encoding="utf-8-sig",
        )

        # 日常错误分析使用验证集。
        if args.split == "validation":
            output = result["output"]

            disagreements = output.loc[
                output["original_label"]
                != output["predicted_label"]
            ].copy()

            disagreements["predicted_confidence"] = np.where(
                disagreements["predicted_label"].eq(1),
                disagreements["positive_probability"],
                1 - disagreements["positive_probability"],
            )

            # 每个类别选取最多 5 条高置信度分歧案例。
            examples = (
                disagreements
                .sort_values(
                    "predicted_confidence",
                    ascending=False,
                )
                .groupby("category_name", sort=False)
                .head(5)
                .assign(**result["context"])
            )

            examples.to_csv(
                report_dir / f"{key}_validation_disagreements.csv",
                index=False,
                encoding="utf-8-sig",
            )

    comparison = pd.DataFrame([
        result["overall"] for result in results
    ])

    comparison.to_csv(
        report_dir / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n模型比较：")
    print(comparison[[
        "version_name",
        "sample_count",
        "accuracy",
        "precision_positive",
        "recall_positive",
        "macro_f1",
    ]].to_string(index=False))

    print(f"\n报告目录：{report_dir}")

    if args.sql_report:
        from export_sql_report import export_report
        with connect_db() as conn:
            keys = ("bert", "tfidf_lr") if any(m["key"] == "bert" for m in manifest["models"]) else ("tfidf_lr", "majority")
            summary = export_report(conn, manifest_path, args.split, model_keys=keys)
        if summary["status"] != "PASS":
            raise SystemExit(2)


if __name__ == "__main__":
    main()