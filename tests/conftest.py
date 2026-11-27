import os
import sys
import uuid
from pathlib import Path

import pytest
from dotenv import load_dotenv
from psycopg import sql

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def pytest_addoption(parser):
    parser.addoption("--run-integration", action="store_true", help="Run local PostgreSQL and app acceptance checks")


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires the local configured PostgreSQL database")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-integration"):
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Use --run-integration with a configured local database"))


@pytest.fixture
def database():
    from import_data import connect_db
    load_dotenv(ROOT / ".env")
    if not os.environ.get("PGPASSWORD"):
        pytest.fail("Configure PGPASSWORD locally; integration tests never prompt for passwords")
    with connect_db() as conn:
        yield conn


@pytest.fixture
def isolated_database(database):
    """Recreate the actual schema transactionally; never insert test rows into public."""
    schema = "efa_acceptance_" + uuid.uuid4().hex[:12]
    with database.transaction(force_rollback=True):
        database.execute("SET LOCAL lock_timeout='3s'")
        database.execute("SET LOCAL statement_timeout='30s'")
        database.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        ddl = (ROOT / "sql/01_schema.sql").read_text(encoding="utf-8")
        ddl = ddl.replace("BEGIN;", "").replace("COMMIT;", "").replace("public.", schema + ".")
        database.execute(ddl)
        database.execute(f"SET LOCAL search_path TO {schema}, pg_catalog")
        database.execute("INSERT INTO categories(category_name) VALUES ('acceptance sample')")
        for i, split in enumerate(("validation", "test"), 1):
            raw = database.execute("""INSERT INTO raw_reviews
                (source_file,source_file_hash,source_row,raw_label,raw_text)
                VALUES ('synthetic.csv',%s,%s,'1','synthetic acceptance text') RETURNING raw_review_id""",
                ("b"*64, i)).fetchone()[0]
            database.execute("""INSERT INTO reviews(raw_review_id,category_id,original_label,
                cleaned_text,text_hash,dataset_split,data_version)
                VALUES (%s,1,1,'synthetic acceptance text',%s,%s,'acceptance_v1')""", (raw, str(i)*64, split))
        database.execute("""INSERT INTO model_versions(version_name,algorithm,data_version,model_path)
            VALUES ('acceptance_model','test','acceptance_v1','models/test')""")
        yield database, schema

