import csv
import hashlib
import io
import os
from getpass import getpass
from pathlib import Path

import psycopg
from dotenv import load_dotenv


# 根据脚本位置确定项目目录，不依赖终端当前所在位置。
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "online_shopping_10_cats.csv"


def connect_db():
    """优先读取本地 .env / PGPASSWORD，未配置时交互输入。"""
    load_dotenv(ROOT / ".env")
    password = os.environ.get("PGPASSWORD") or getpass("输入项目数据库密码：")
    return psycopg.connect(
        host="127.0.0.1",
        port=5432,
        dbname="ecommerce_feedback_analytics",
        user="ecommerce_app",
        password=password,
        connect_timeout=10,
    )


def read_source():
    """读取同一份文件内容，返回文件哈希和原始记录。"""
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"找不到数据文件：{DATA_FILE}")

    content = DATA_FILE.read_bytes()
    source_hash = hashlib.sha256(content).hexdigest()

    # utf-8-sig 同时兼容带 BOM 和不带 BOM 的 UTF-8 文件。
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text, newline=""))

    expected_columns = {"cat", "label", "review"}
    actual_columns = reader.fieldnames or []

    if (
        len(actual_columns) != 3
        or set(actual_columns) != expected_columns
    ):
        raise ValueError(
            f"CSV 字段应为 cat、label、review，实际为：{actual_columns}"
        )

    rows = list(reader)

    if not rows:
        raise ValueError("CSV 中没有数据记录。")

    for number, row in enumerate(rows, start=1):
        # 检查字段数量异常；空字符串本身是允许的。
        if None in row or any(
            row[column] is None for column in expected_columns
        ):
            raise ValueError(f"第 {number} 条数据记录的字段数量异常。")

    return source_hash, rows


def main():
    source_hash, rows = read_source()

    print(f"数据文件：{DATA_FILE}")
    print(f"CSV 数据记录数：{len(rows)}")

    with connect_db() as conn:
        with conn.cursor() as cur:
            # 临时表只在本次事务中存在，用于批量导入。
            cur.execute("""
                CREATE TEMP TABLE import_stage (
                    source_row INTEGER PRIMARY KEY,
                    raw_category TEXT,
                    raw_label TEXT,
                    raw_text TEXT
                ) ON COMMIT DROP
            """)

            with cur.copy("""
                COPY import_stage (
                    source_row, raw_category, raw_label, raw_text
                )
                FROM STDIN
            """) as copy:
                for number, row in enumerate(rows, start=1):
                    copy.write_row((
                        number,
                        row["cat"],
                        row["label"],
                        row["review"],
                    ))

            # 已存在的“文件哈希＋记录序号”自动跳过。
            cur.execute("""
                INSERT INTO public.raw_reviews (
                    source_file,
                    source_file_hash,
                    source_row,
                    raw_category,
                    raw_label,
                    raw_text
                )
                SELECT
                    %s,
                    %s,
                    source_row,
                    raw_category,
                    raw_label,
                    raw_text
                FROM import_stage
                ORDER BY source_row
                ON CONFLICT (source_file_hash, source_row)
                DO NOTHING
            """, (DATA_FILE.name, source_hash))

            inserted = cur.rowcount

            cur.execute("""
                SELECT COUNT(*)
                FROM public.raw_reviews
                WHERE source_file_hash = %s
            """, (source_hash,))

            stored_count = cur.fetchone()[0]

            if stored_count != len(rows):
                raise RuntimeError(
                    f"记录数不一致：CSV={len(rows)}，"
                    f"数据库={stored_count}。本次导入将回滚。"
                )

    # 离开连接上下文且没有异常，事务才提交成功。
    print(f"本次新增：{inserted} 条")
    print(f"本次跳过已存在记录：{len(rows) - inserted} 条")
    print(f"数据库中该文件的记录数：{stored_count}")
    print("原始数据导入完成，行数核对通过。")


if __name__ == "__main__":
    main()