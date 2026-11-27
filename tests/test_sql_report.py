"""Deterministic checks for report failures that would otherwise look valid."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import calculate_metrics
from export_sql_report import (
    compare_saved_report, metric_differences, render_analysis_sql,
    run_analysis_sql, table,
)
import pytest


def test_majority_metrics_include_zero_f1_for_negative_class():
    actual = calculate_metrics([0, 0, 1, 1], [1, 1, 1, 1])
    sql_metrics = dict(actual, accuracy=0.5, precision_positive=0.5,
                       recall_positive=1, macro_f1=0.333333)
    assert metric_differences(sql_metrics, actual) == []


def test_rounding_is_tolerated_but_count_and_real_score_errors_are_not():
    metrics = calculate_metrics([0, 1, 1], [0, 0, 1])
    assert not metric_differences(dict(metrics, accuracy=0.666667), metrics)
    assert metric_differences(dict(metrics, accuracy=0.67), metrics)
    assert metric_differences(dict(metrics, sample_count=4), metrics)


def test_nonfinite_or_missing_metrics_cannot_pass():
    metrics = calculate_metrics([0, 1], [0, 1])
    assert metric_differences(dict(metrics, macro_f1=float("nan")), metrics)
    assert metric_differences({}, metrics)


def test_correct_metrics_from_wrong_split_are_rejected():
    metrics = calculate_metrics([0, 1], [0, 1])
    context = {"data_version": "v1", "split": "validation", "model_id": 1,
               "version_name": "a"}
    saved = {**metrics, **context, "split": "test"}
    assert compare_saved_report(saved, metrics, context) == ["context.split"]


def test_markdown_handles_comment_pipes_newlines_and_html():
    result = table([{"text": "a|b\n<script>"}])
    assert "a&#124;b<br>&lt;script&gt;" in result


def test_empty_results_are_explicit():
    assert "无记录" in table([])


def test_sql_config_uses_literals_and_requires_one_definition():
    context = {"data_version": "v'1", "split": "validation",
               "model_a": "a", "model_b": "b"}
    result = render_analysis_sql(
        "CREATE OR REPLACE TEMP VIEW efa_config AS SELECT 'old'; SELECT 1;",
        None, context)
    assert "'v''1'::text" in result
    assert result.endswith("SELECT 1;")
    with pytest.raises(ValueError, match="exactly one"):
        render_analysis_sql("SELECT 1", None, context)


def test_changed_sql_result_count_is_not_silently_mapped():
    class Cursor:
        description = None
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, *args, **kwargs): pass
        def nextset(self): return None
    class Connection:
        def cursor(self): return Cursor()
    with pytest.raises(ValueError, match="result sets"):
        run_analysis_sql(Connection(), "SELECT 1")


def test_missing_model_predictions_are_reported_instead_of_hidden():
    import uuid
    missing_directory = Path(__file__).parent / uuid.uuid4().hex
    from export_sql_report import reconcile

    class Connection:
        def execute(self, *args):
            return self
        def fetchall(self):
            return [("B", "sample", 0, 0), ("B", "sample", 1, 1)]

    metric = calculate_metrics([0, 1], [0, 1])
    results = {
        "category_distribution": [{"category_name": "sample", "sample_count": 2}],
        "sql_metrics": [
            {"model_role": "B", "category_name": name, **metric}
            for name in ("全部类别", "sample")
        ],
    }
    models = [
        {"key": "a", "model_id": 1, "version_name": "a_v1"},
        {"key": "b", "model_id": 2, "version_name": "b_v1"},
    ]
    checks, _ = reconcile(
        Connection(), results, models,
        {"data_version": "v1", "split": "validation"}, missing_directory, [])
    assert len(checks) == 4
    assert all(r["sql_vs_python"] == "FAIL" for r in checks if r["model_role"] == "A")
    assert all(r["sql_vs_python"] == "PASS" for r in checks if r["model_role"] == "B")
    assert all(r["saved_vs_current"] == "MISSING" for r in checks if r["model_role"] == "B")
