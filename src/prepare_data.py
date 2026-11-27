import hashlib
import json
import re
import unicodedata

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from import_data import ROOT, connect_db, read_source


SEED = 42

# 以后修改清洗逻辑时，将此版本号改为 "2"、"3"……
PIPELINE_REVISION = "1"


def normalize_text(value):
    """统一文字形式和空白，保留否定词、标点及其他文字。"""
    text = unicodedata.normalize("NFKC", value or "")
    return re.sub(r"\s+", " ", text).strip()


def hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strata(frame):
    """以“类别＋标签”作为分层依据。"""
    return frame["category"] + "\t" + frame["label"].astype(str)


def main():
    source_hash, source_rows = read_source()

    config = {
        "source_sha256": source_hash,
        "pipeline_revision": PIPELINE_REVISION,
        "normalization": "NFKC_and_whitespace",
        "deduplication": "text_hash_keep_first_source_row",
        "seed": SEED,
        "split_ratios": [0.70, 0.15, 0.15],
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
    }

    # 相同文件、配置和依赖版本得到相同的数据版本。
    config_bytes = json.dumps(
        config, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")

    data_version = (
        "reviews_v"
        + PIPELINE_REVISION
        + "_"
        + hashlib.sha256(config_bytes).hexdigest()[:16]
    )

    with connect_db() as conn:
        records = conn.execute("""
            SELECT
                raw_review_id,
                source_row,
                raw_category,
                raw_label,
                raw_text
            FROM public.raw_reviews
            WHERE source_file_hash = %s
            ORDER BY source_row
        """, (source_hash,)).fetchall()

        if len(records) != len(source_rows):
            raise RuntimeError(
                "数据库中的原始记录数量与 CSV 不一致，"
                "请先运行 import_data.py。"
            )

        actual_numbers = [row[1] for row in records]
        expected_numbers = list(range(1, len(source_rows) + 1))

        if actual_numbers != expected_numbers:
            raise RuntimeError("原始记录序号不完整，请检查导入结果。")

        df = pd.DataFrame(records, columns=[
            "raw_review_id",
            "source_row",
            "raw_category",
            "raw_label",
            "raw_text",
        ])

        # 原始字段保留，规范化结果写入新字段。
        df["category"] = df["raw_category"].map(normalize_text)
        df["cleaned_text"] = df["raw_text"].map(normalize_text)
        df["text_hash"] = df["cleaned_text"].map(hash_text)

        df["label"] = (
            df["raw_label"]
            .fillna("")
            .str.strip()
            .map({"0": 0, "1": 1})
        )

        df["reason"] = ""
        df["dataset_split"] = ""

        # 按顺序记录每条被排除记录的第一个原因。
        checks = [
            ("empty_text", df["cleaned_text"].eq("")),
            ("empty_category", df["category"].eq("")),
            ("invalid_label", df["label"].isna()),
        ]

        for reason, mask in checks:
            df.loc[df["reason"].eq("") & mask, "reason"] = reason

        # 相同文本出现不同标签：整组隔离。
        eligible = df.loc[df["reason"].eq("")]
        label_counts = eligible.groupby("text_hash")["label"].nunique()
        conflict_hashes = label_counts[label_counts > 1].index

        conflict_mask = (
            df["reason"].eq("")
            & df["text_hash"].isin(conflict_hashes)
        )
        df.loc[conflict_mask, "reason"] = "label_conflict"

        # 对剩余文本去重，保留原始记录序号最小的一条。
        eligible = df.loc[df["reason"].eq("")]
        duplicate_mask = eligible.duplicated("text_hash", keep="first")
        duplicate_indexes = eligible.index[duplicate_mask]

        df.loc[duplicate_indexes, "reason"] = "duplicate_text"

        clean = df.loc[df["reason"].eq("")].copy()

        if clean.empty:
            raise RuntimeError("清洗后没有可用样本，请检查原始数据。")

        clean["label"] = clean["label"].astype(int)

        # 此时每种文本只有一条记录，再进行分层划分。
        try:
            train, remaining = train_test_split(
                clean,
                test_size=0.30,
                random_state=SEED,
                stratify=strata(clean),
            )

            validation, test = train_test_split(
                remaining,
                test_size=0.50,
                random_state=SEED,
                stratify=strata(remaining),
            )
        except ValueError as exc:
            counts = clean.groupby(["category", "label"]).size()
            raise RuntimeError(
                "无法按类别和标签分层划分，可能有分组样本过少。\n"
                f"各组数量：\n{counts.to_string()}"
            ) from exc

        clean.loc[train.index, "dataset_split"] = "train"
        clean.loc[validation.index, "dataset_split"] = "validation"
        clean.loc[test.index, "dataset_split"] = "test"

        df.loc[clean.index, "dataset_split"] = clean["dataset_split"]

        # 转成普通 Python 类型，供数据库写入及一致性检查使用。
        samples = [
            (
                int(row.raw_review_id),
                row.category,
                int(row.label),
                row.cleaned_text,
                row.text_hash,
                row.dataset_split,
            )
            for row in clean.itertuples(index=False)
        ]

        # 已有相同版本时，先核对内容，禁止悄悄覆盖。
        existing = conn.execute("""
            SELECT
                r.raw_review_id,
                c.category_name,
                r.original_label,
                r.cleaned_text,
                r.text_hash,
                r.dataset_split
            FROM public.reviews AS r
            JOIN public.categories AS c
                ON c.category_id = r.category_id
            WHERE r.data_version = %s
        """, (data_version,)).fetchall()

        inserted = 0

        if existing:
            if (
                len(existing) != len(samples)
                or set(existing) != set(samples)
            ):
                raise RuntimeError(
                    "相同数据版本已经存在，但内容与本次结果不同。"
                    "请检查数据；若修改了清洗逻辑，请更新 "
                    "PIPELINE_REVISION。"
                )
        else:
            with conn.cursor() as cur:
                cur.executemany("""
                    INSERT INTO public.categories (category_name)
                    VALUES (%s)
                    ON CONFLICT (category_name) DO NOTHING
                """, [
                    (name,)
                    for name in sorted(clean["category"].unique())
                ])

                category_ids = dict(cur.execute("""
                    SELECT category_name, category_id
                    FROM public.categories
                """).fetchall())

                with cur.copy("""
                    COPY public.reviews (
                        raw_review_id,
                        category_id,
                        original_label,
                        cleaned_text,
                        text_hash,
                        dataset_split,
                        data_version
                    )
                    FROM STDIN
                """) as copy:
                    for (
                        raw_id,
                        category,
                        label,
                        text,
                        text_hash,
                        split,
                    ) in samples:
                        copy.write_row((
                            raw_id,
                            category_ids[category],
                            label,
                            text,
                            text_hash,
                            split,
                            data_version,
                        ))

            inserted = len(samples)

    # 数据库事务成功提交后，再输出清洗报告。
    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    df["result"] = df["reason"].replace({"": "kept"})
    df["data_version"] = data_version

    # 重复记录可以追溯到最终保留的原始记录。
    representative_ids = clean.set_index("text_hash")["raw_review_id"]
    df["retained_raw_review_id"] = (
        df["text_hash"].map(representative_ids).astype("Int64")
    )

    audit_path = report_dir / f"cleaning_audit_{data_version}.csv"
    summary_path = report_dir / f"cleaning_summary_{data_version}.json"

    df.to_csv(audit_path, index=False, encoding="utf-8-sig")

    summary = {
        "data_version": data_version,
        "config": config,
        "raw_rows": len(df),
        "kept_rows": len(clean),
        "excluded_rows": len(df) - len(clean),
        "results": {
            str(key): int(value)
            for key, value in df["result"].value_counts().items()
        },
        "split_counts": {
            str(key): int(value)
            for key, value in clean["dataset_split"].value_counts().items()
        },
        "category_label_split_counts": (
            clean.groupby(["category", "label", "dataset_split"])
            .size()
            .reset_index(name="count")
            .to_dict("records")
        ),
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"数据版本：{data_version}")
    print(f"原始记录：{len(df)} 条")
    print(f"保留样本：{len(clean)} 条")
    print(f"排除记录：{len(df) - len(clean)} 条")
    print(f"本次新增整理后样本：{inserted} 条")

    if inserted == 0:
        print("该版本已存在且内容一致，已复用，没有重复写入。")

    print("\n清洗结果：")
    print(df["result"].value_counts().to_string())

    print("\n数据划分：")
    print(clean["dataset_split"].value_counts().to_string())

    print(f"\n逐条审计报告：{audit_path}")
    print(f"汇总报告：{summary_path}")


if __name__ == "__main__":
    main()