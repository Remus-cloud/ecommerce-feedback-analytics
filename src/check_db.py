from getpass import getpass

import psycopg

with psycopg.connect(
    host="127.0.0.1",
    port=5432,
    dbname="ecommerce_feedback_analytics",
    user="ecommerce_app",
    password=getpass("输入项目数据库密码："),
) as conn:
    result = conn.execute(
        "SELECT current_database(), current_user"
    ).fetchone()
    print(result)