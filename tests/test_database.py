import json
from pathlib import Path

import psycopg
import pytest

from annotation_service import save_annotation

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


def test_live_split_has_no_leakage_and_matches_manifest(database):
    manifest = json.loads((ROOT / "models/latest_baseline_run.json").read_text(encoding="utf-8"))
    version = manifest["data_version"]
    leakage = database.execute("""SELECT text_hash FROM public.reviews WHERE data_version=%s
        GROUP BY text_hash HAVING count(DISTINCT dataset_split)>1""", (version,)).fetchall()
    assert not leakage
    counts = dict(database.execute("SELECT dataset_split,count(*) FROM public.reviews WHERE data_version=%s GROUP BY dataset_split", (version,)).fetchall())
    assert counts["train"] == manifest["train_count"]
    assert counts["validation"] == manifest["validation_count"]


def test_prediction_uniqueness_and_foreign_keys(isolated_database):
    conn, _ = isolated_database
    conn.execute("INSERT INTO predictions(model_id,review_id,predicted_label,positive_probability) VALUES (1,1,1,0.8)")
    with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
        conn.execute("INSERT INTO predictions(model_id,review_id,predicted_label,positive_probability) VALUES (1,1,1,0.8)")
    with pytest.raises(psycopg.errors.ForeignKeyViolation), conn.transaction():
        conn.execute("INSERT INTO predictions(model_id,review_id,predicted_label,positive_probability) VALUES (1,999,1,0.8)")
    assert conn.execute("SELECT count(*) FROM predictions").fetchone()[0] == 1


def test_raw_import_conflict_is_idempotent(isolated_database):
    conn, _ = isolated_database
    before = conn.execute("SELECT count(*) FROM raw_reviews").fetchone()[0]
    conn.execute("""INSERT INTO raw_reviews(source_file,source_file_hash,source_row)
        VALUES ('synthetic.csv',%s,1) ON CONFLICT(source_file_hash,source_row) DO NOTHING""", ("b"*64,))
    assert conn.execute("SELECT count(*) FROM raw_reviews").fetchone()[0] == before


def test_annotation_deduplication_preserves_history_and_original_label(isolated_database):
    conn, schema = isolated_database
    first = save_annotation(conn, 1, "acceptance_v1", 0, "test reason", "acceptance", schema=schema)
    duplicate = save_annotation(conn, 1, "acceptance_v1", 0, "test reason", "acceptance", schema=schema)
    assert first[1] and duplicate == (first[0], False)
    second = save_annotation(conn, 1, "acceptance_v1", 1, "second reason", "acceptance", schema=schema)
    assert second[1] and second[0] != first[0]
    assert conn.execute("SELECT count(*) FROM annotations").fetchone()[0] == 2
    assert conn.execute("SELECT original_label FROM reviews WHERE review_id=1").fetchone()[0] == 1


def test_annotation_rolls_back_on_failure(isolated_database):
    conn, schema = isolated_database
    with pytest.raises(RuntimeError, match="simulated failure"), conn.transaction():
        save_annotation(conn, 1, "acceptance_v1", 0, "test reason", "acceptance", schema=schema)
        raise RuntimeError("simulated failure")
    assert conn.execute("SELECT count(*) FROM annotations").fetchone()[0] == 0


@pytest.mark.parametrize("review_id,version", [(2,"acceptance_v1"), (1,"wrong_version"), (999,"acceptance_v1")])
def test_annotation_rejects_test_split_wrong_version_and_missing_review(isolated_database, review_id, version):
    conn, schema = isolated_database
    with pytest.raises(ValueError):
        save_annotation(conn, review_id, version, 0, "reason", "acceptance", schema=schema)
    assert conn.execute("SELECT count(*) FROM annotations").fetchone()[0] == 0

