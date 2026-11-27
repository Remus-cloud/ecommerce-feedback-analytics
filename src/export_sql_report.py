"""Export SQL analysis, metric reconciliation and reversible index measurements."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

from psycopg import sql

from evaluate import calculate_metrics
from import_data import ROOT, connect_db

RESULT_NAMES = (
    "coverage", "category_distribution", "sql_metrics", "model_comparison",
    "review_candidates", "missing_predictions", "annotation_history",
)
COUNT_FIELDS = ("sample_count", "tn", "fp", "fn", "tp")
SCORE_FIELDS = ("accuracy", "precision_positive", "recall_positive", "macro_f1")
METRIC_FIELDS = COUNT_FIELDS + SCORE_FIELDS
TOLERANCE = 0.00000051  # The existing SQL rounds scores to six decimals.


def json_default(value):
    if isinstance(value, (datetime, Path)):
        return value.isoformat() if isinstance(value, datetime) else str(value)
    return float(value)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               default=json_default, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(rows, columns=None, limit=None):
    if not rows:
        return "无记录。\n"
    columns = columns or list(rows[0])
    def cell(value):
        if value is None:
            return ""
        value = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return value.replace("|", "&#124;").replace("\r", " ").replace("\n", "<br>")
    lines = ["| " + " | ".join(map(cell, columns)) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows[:limit] if limit else rows:
        lines.append("| " + " | ".join(cell(row.get(k)) for k in columns) + " |")
    return "\n".join(lines) + "\n"


def render_analysis_sql(source, conn, context):
    """Keep the hand-written SQL usable in pgAdmin; replace only its config view."""
    config = sql.SQL(
        "CREATE OR REPLACE TEMP VIEW efa_config AS SELECT "
        "{}::text AS data_version, {}::text AS dataset_split, "
        "{}::text AS model_a, {}::text AS model_b;"
    ).format(*(sql.Literal(context[k]) for k in
               ("data_version", "split", "model_a", "model_b"))).as_string(conn)
    pattern = r"CREATE OR REPLACE TEMP VIEW efa_config AS\b.*?;"
    rendered, count = re.subn(pattern, lambda _: config, source,
                             flags=re.IGNORECASE | re.DOTALL)
    if count != 1:
        raise ValueError("02_analysis.sql must contain exactly one efa_config definition.")
    return rendered


def run_analysis_sql(conn, statement):
    results, columns = {}, {}
    with conn.cursor() as cur:
        cur.execute(statement, prepare=False)
        index = 0
        while True:
            if cur.description:
                if index >= len(RESULT_NAMES):
                    raise ValueError("Unexpected extra SQL result set; update RESULT_NAMES.")
                name = RESULT_NAMES[index]
                fields = [c.name for c in cur.description]
                columns[name] = fields
                results[name] = [dict(zip(fields, row)) for row in cur.fetchall()]
                index += 1
            if not cur.nextset():
                break
    if index != len(RESULT_NAMES):
        raise ValueError(f"Expected {len(RESULT_NAMES)} result sets, got {index}.")
    required = {
        "coverage": {"model_role", "expected_count", "prediction_count", "missing_count"},
        "category_distribution": {"category_name", "sample_count"},
        "sql_metrics": {"model_role", "category_name", *METRIC_FIELDS},
        "model_comparison": {"paired_count", "only_a_correct", "only_b_correct"},
        "review_candidates": {"review_id", "cleaned_text"},
        "missing_predictions": {"version_name", "review_id"},
        "annotation_history": {"review_id", "reviewed_label"},
    }
    for name, fields in required.items():
        if not fields <= set(columns[name]):
            raise ValueError(f"SQL result schema changed: {name}.")
    return results, columns


def metric_differences(actual, expected):
    differences = []
    for field in METRIC_FIELDS:
        if field not in actual or field not in expected:
            differences.append(f"{field}: missing")
            continue
        a, b = float(actual[field]), float(expected[field])
        tolerance = TOLERANCE if field in SCORE_FIELDS else 0
        if not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > tolerance:
            differences.append(f"{field}: {a} != {b}")
    return differences


def compare_saved_report(saved, python_metrics, expected_context):
    differences = [f"context.{k}" for k, v in expected_context.items()
                   if str(saved.get(k)) != str(v)]
    return differences + metric_differences(saved, python_metrics)


def reconcile(conn, results, models, context, evaluation_dir, input_files):
    """Independently recompute metrics with the existing sklearn implementation."""
    raw = conn.execute("""
        SELECT model_role, category_name, original_label, predicted_label
        FROM efa_predictions ORDER BY model_role, review_id
    """).fetchall()
    sql_rows = {(r["model_role"], r["category_name"]): r for r in results["sql_metrics"]}
    expected_keys = set()
    checks, metrics_output = [], []
    for role, item in zip(("A", "B"), models):
        role_rows = [r for r in raw if r[0] == role]
        categories = [r["category_name"] for r in results["category_distribution"]]
        saved_rows = {}
        overall_path = evaluation_dir / f"{item['key']}_metrics.json"
        category_path = evaluation_dir / f"{item['key']}_by_category.csv"
        if overall_path.is_file():
            input_files.append(overall_path)
            saved_rows["全部类别"] = json.loads(overall_path.read_text(encoding="utf-8"))
        if category_path.is_file():
            input_files.append(category_path)
            with category_path.open(encoding="utf-8-sig", newline="") as f:
                category_records = list(csv.DictReader(f))
            for record in category_records:
                key = record["category_name"]
                if key in saved_rows:
                    raise ValueError(f"Duplicate saved category metric: {key}")
                saved_rows[key] = record
        for category in ["全部类别"] + categories:
            group = role_rows if category == "全部类别" else [
                r for r in role_rows if r[1] == category]
            expected_keys.add((role, category))
            row = sql_rows.get((role, category))
            status = {"model_role": role, "category_name": category}
            if not group:
                checks.append({**status, "sql_vs_python": "FAIL",
                               "saved_vs_current": "NOT_CHECKED", "details": "没有预测"})
                continue
            metrics = calculate_metrics([r[2] for r in group], [r[3] for r in group])
            metrics_output.append({**status, **metrics})
            diff = metric_differences(row or {}, metrics)
            saved = saved_rows.get(category)
            expected_context = {
                "model_id": item["model_id"], "version_name": item["version_name"],
                "data_version": context["data_version"], "split": context["split"],
            }
            saved_diff = (compare_saved_report(saved, metrics, expected_context)
                          if saved is not None else ["未找到原 Python 评估文件"])
            checks.append({
                **status, "sql_vs_python": "FAIL" if diff else "PASS",
                "saved_vs_current": ("MISSING" if saved is None else
                                     "FAIL" if saved_diff else "PASS"),
                "details": "; ".join(diff + saved_diff),
            })
    if not set(sql_rows) <= expected_keys or len(sql_rows) != len(results["sql_metrics"]):
        raise ValueError("SQL metrics contain missing, extra or duplicate model/category groups.")
    return checks, metrics_output


def benchmark_index(conn, category, repeats):
    """Use a savepoint: the experimental index is rolled back even on errors."""
    index_name = "efa_report_probe_" + uuid.uuid4().hex[:12]
    query = sql.SQL("""
        SELECT review_id, original_label, LEFT(cleaned_text, 100) AS text_preview
        FROM efa_scope WHERE category_name = {}
        ORDER BY review_id LIMIT 50
    """).format(sql.Literal(category)).as_string(conn)
    ddl = sql.SQL(
        "CREATE INDEX {} ON public.reviews "
        "(data_version, dataset_split, category_id, review_id)"
    ).format(sql.Identifier(index_name)).as_string(conn)
    result = {
        "status": "NOT_RUN", "category": category, "limit": 50,
        "repeats": repeats, "warmups_per_phase": 1, "query": query,
        "experimental_index": index_name, "index_ddl": ddl,
        "existing_indexes": [
            dict(zip(("table", "name", "definition"), r)) for r in conn.execute("""
                SELECT tablename, indexname, indexdef FROM pg_indexes
                WHERE schemaname = 'public' AND tablename IN ('reviews','categories','predictions')
                ORDER BY tablename, indexname
            """).fetchall()
        ],
        "caveat": "沿用当前统计信息和现有索引；每阶段预热一次，再重复测量。"
                  "缓存、测量顺序和并发负载会影响耗时，本次结果不代表普遍加速。",
    }
    try:
        with conn.transaction(force_rollback=True):
            conn.execute("SET LOCAL lock_timeout = '3s'")
            conn.execute("SET LOCAL statement_timeout = '30s'")
            result["matching_rows"] = conn.execute(
                "SELECT count(*) FROM efa_scope WHERE category_name=%s", (category,)
            ).fetchone()[0]
            if not result["matching_rows"]:
                raise ValueError("索引实验类别在当前范围内没有样本。")
            def explain():
                return conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query).fetchone()[0][0]
            result["before_warmup"] = explain()
            result["before"] = [explain() for _ in range(repeats)]
            conn.execute(ddl)
            result["after_warmup"] = explain()
            result["after"] = [explain() for _ in range(repeats)]
            before = statistics.median(p["Execution Time"] for p in result["before"])
            after = statistics.median(p["Execution Time"] for p in result["after"])
            result.update(
                before_median_ms=before, after_median_ms=after,
                change_percentage=(after - before) / before * 100 if before else None,
                status="COMPLETED",
                conclusion=f"执行时间中位数：添加索引前 {before:.3f} ms，"
                           f"添加后 {after:.3f} ms。"
                           + ("本次测量添加后更低。" if after < before else
                              "本次测量没有观察到更低耗时。")
            )
    except Exception as exc:
        result.update(status="FAILED", error=type(exc).__name__,
                      conclusion="索引实验未完成，不能宣称存在优化收益。")
    result["index_rolled_back"] = conn.execute(
        "SELECT to_regclass(%s) IS NULL", ("public." + index_name,)
    ).fetchone()[0]
    if not result["index_rolled_back"]:
        raise RuntimeError("Experimental index was not rolled back.")
    return result


def render_report(bundle):
    c, r = bundle["context"], bundle["results"]
    checks, experiment = bundle["checks"], bundle["index_experiment"]
    fence = chr(96) * 3
    sections = [
        "# SQL 分析结果记录\n",
        f"- 生成时间：{bundle['generated_at']}",
        f"- 分析运行：{bundle['analysis_run_id']}",
        f"- 训练运行：{c['training_run_id']}",
        f"- 数据版本：{c['data_version']}",
        f"- 集合：{c['split']}；原始标签 0=负向、1=正向",
        f"- 模型 A：{c['model_a']}",
        f"- 模型 B：{c['model_b']}",
        f"- 验收状态：{bundle['status']}",
        "\n## 1. 类别分布\n",
        f"当前 SQL 范围共 {c['scope_count']:,} 条；"
        f"清洗报告记录的该集合数量：{c['expected_count']}。",
        "标签分布仅描述本语料，不代表真实市场好评率。\n",
        table(r["category_distribution"]),
        "## 2. 评估指标与 SQL / Python 核对\n",
        "正向为类别 1；Macro-F1 对标签 0、1 等权平均，零分母按 0 处理。"
        "SQL 保留六位小数，浮点核对容差为 0.00000051；数量必须完全一致。",
        "Python 使用现有 calculate_metrics 对本次数据库预测重新计算，"
        "另核对原 evaluate.py 保存的总体 JSON 和分类别 CSV。\n",
        table(r["sql_metrics"]),
        table(checks["metric_reconciliation"]),
        "## 3. 同一批样本的模型比较\n",
        "共同样本为 A、B 均有预测的评论交集。改善指 B 错而 A 对；"
        "退步指 B 对而 A 错；准确率差值为 A 减 B，单位为百分点。\n",
        table(r["model_comparison"]),
        "## 4. 待复核候选\n",
        "规则：模型 A 与原标签不一致，且没有人工复核记录；"
        "按预测类别概率降序、review_id 升序，每类最多 5 条。"
        "预测概率未经校准，分歧也可能来自原标签错误。\n",
        f"本次共选出 {len(r['review_candidates'])} 条；以下展示最多 10 条，完整记录见 CSV。\n",
        table(r["review_candidates"], limit=10),
        "## 5. 缺失预测\n",
        table(r["coverage"]),
        f"A、B 合计缺失记录：{len(r['missing_predictions'])} 条。\n",
        "## 6. 人工复核历史\n",
        f"本次范围内 {len(r['annotation_history'])} 条；"
        f"全库 {c['annotations_all_count']} 条。"
        + ("当前范围尚无人工复核记录，未生成虚构复核案例。\n"
           if not r["annotation_history"] else "\n"),
        table(r["annotation_history"], limit=10),
        "## 7. 索引实验\n",
        f"状态：{experiment['status']}。",
        experiment.get("conclusion", "本次未运行索引实验。"),
        experiment.get("caveat", ""),
    ]
    if experiment["status"] == "COMPLETED":
        sections += [
            f"范围：本次数据版本 / 集合，类别 {experiment['category']}，"
            f"匹配 {experiment['matching_rows']} 条，返回最多 50 条。",
            f"每阶段预热 1 次，记录 {experiment['repeats']} 次；"
            "计划和各轮耗时完整保存于 index_experiment.json。",
            "临时实验索引已回滚，现有索引保持原样。",
            f"\n{fence}sql\n{experiment['query'].strip()};\n{experiment['index_ddl']};\n{fence}",
        ]
        for phase, label in (("before", "添加前"), ("after", "添加后")):
            sections += [f"\n### {label}执行计划（第一轮）\n",
                         fence + "json\n" + json.dumps(experiment[phase][0],
                             ensure_ascii=False, indent=2, default=json_default) + "\n" + fence]
    sections += ["\n## 8. 验收与证据\n", table(checks["acceptance"]),
                 "报告刷新模型与复核表的规划统计信息，不修改业务记录；"
                 "SQL 临时视图随连接关闭释放。"
                 "每次报告使用一个可重复读快照，索引创建仅用于可回滚的测量。",
                 "本次产物目录：" + bundle["artifact_directory"],
                 "目录中保留实际执行 SQL、输入文件哈希、CSV、完整 JSON 和执行计划。"
                 "验证集用于日常分析；测试集报告只用于最终评估，避免据此调参。"]
    return "\n\n".join(sections) + "\n"


def export_report(conn, manifest_path, split="validation", root=ROOT,
                  index_experiment=True, repeats=5, category="手机",
                  model_keys=("tfidf_lr", "majority")):
    root, manifest_path = Path(root), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(model_keys) != 2 or model_keys[0] == model_keys[1]:
        raise ValueError("Choose two different model keys.")
    models = []
    for key in model_keys:
        matches = [m for m in manifest["models"] if m["key"] == key]
        if len(matches) != 1:
            raise ValueError(f"Model key must have exactly one match: {key}")
        models.append(matches[0])
    if models[0]["model_id"] == models[1]["model_id"]:
        raise ValueError("Models A and B must be different.")
    context = {
        "training_run_id": manifest["run_id"], "data_version": manifest["data_version"],
        "split": split, "model_a": models[0]["version_name"], "model_b": models[1]["version_name"],
    }
    analysis_path = root / "sql" / "02_analysis.sql"
    cleaning_path = root / "reports" / f"cleaning_summary_{context['data_version']}.json"
    inputs = [manifest_path, analysis_path, Path(__file__), root / "src" / "evaluate.py"]
    expected = None
    if cleaning_path.is_file():
        cleaning = json.loads(cleaning_path.read_text(encoding="utf-8"))
        if cleaning["data_version"] != context["data_version"]:
            raise ValueError("Cleaning summary data version mismatch.")
        expected = cleaning["split_counts"].get(split)
        inputs.append(cleaning_path)
    if split == "validation":
        if expected is not None and expected != manifest["validation_count"]:
            raise ValueError("Manifest and cleaning summary disagree on validation count.")
        expected = manifest["validation_count"]
    context["expected_count"] = expected
    evaluation_dir = root / "reports" / f"{manifest['run_id']}_{split}"
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        conn.execute("SET LOCAL statement_timeout = '60s'")
        for item in models:
            registered = conn.execute("""
                SELECT version_name, data_version FROM public.model_versions WHERE model_id=%s
            """, (item["model_id"],)).fetchone()
            if registered != (item["version_name"], context["data_version"]):
                raise ValueError("Manifest and database model registration do not match.")
        executed_sql = render_analysis_sql(analysis_path.read_text(encoding="utf-8"), conn, context)
        print("正在运行 SQL 分析并刷新模型 / 复核表统计信息...", flush=True)
        results, columns = run_analysis_sql(conn, executed_sql)
        if {r["model_role"] for r in results["coverage"]} != {"A", "B"}:
            raise ValueError("Both model A and model B must exist in the analysis scope.")
        context["scope_count"] = sum(r["sample_count"] for r in results["category_distribution"])
        if context["scope_count"] == 0:
            raise ValueError("No reviews in the selected scope.")
        context["annotations_all_count"] = conn.execute(
            "SELECT count(*) FROM public.annotations").fetchone()[0]
        metric_checks, python_metrics = reconcile(
            conn, results, models, context, evaluation_dir, inputs)
        print("指标核对完成，正在记录索引实验...", flush=True)
        experiment = (benchmark_index(conn, category, repeats) if index_experiment else
                      {"status": "SKIPPED", "conclusion": "使用 --skip-index，未测量索引收益。"})
        coverage_ok = all(r["missing_count"] == 0 and
                          r["prediction_count"] == context["scope_count"]
                          for r in results["coverage"])
        acceptance = [
            {"check": "样本总数与清洗 / 划分记录一致", "status":
             "PASS" if expected == context["scope_count"] else "MISSING" if expected is None else "FAIL"},
            {"check": "模型 A、B 预测齐全", "status": "PASS" if coverage_ok and
             not results["missing_predictions"] else "FAIL"},
            {"check": "总体及分类别 SQL / Python 指标一致", "status":
             "PASS" if all(r["sql_vs_python"] == "PASS" for r in metric_checks) else "FAIL"},
            {"check": "本次指标与原 Python 报告一致", "status":
             "PASS" if all(r["saved_vs_current"] == "PASS" for r in metric_checks) else "FAIL"},
            {"check": "共同样本覆盖完整分析范围", "status":
             "PASS" if results["model_comparison"][0]["paired_count"] == context["scope_count"] else "FAIL"},
            {"check": "实测索引前后计划并回滚实验索引", "status":
             "PASS" if experiment["status"] == "COMPLETED" else experiment["status"]},
        ]
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    directory = root / "reports" / "sql_analysis_runs" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    bundle = {
        "schema_version": 1, "generated_at": now.isoformat(), "analysis_run_id": run_id,
        "context": context, "status": "PASS" if all(r["status"] == "PASS" for r in acceptance) else "INCOMPLETE",
        "artifact_directory": directory.relative_to(root).as_posix(),
        "inputs": [{"path": p.relative_to(root).as_posix(), "sha256": digest(p)}
                   for p in dict.fromkeys(inputs)],
        "results": results, "python_metrics": python_metrics,
        "checks": {"metric_reconciliation": metric_checks, "acceptance": acceptance},
        "index_experiment": experiment,
    }
    for name, rows in results.items():
        with (directory / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns[name])
            writer.writeheader()
            writer.writerows(rows)
    for name, rows in (("metric_reconciliation", metric_checks), ("python_metrics", python_metrics)):
        with (directory / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (directory / "executed_analysis.sql").write_text(executed_sql, encoding="utf-8")
    save_json(directory / "index_experiment.json", experiment)
    save_json(directory / "results.json", bundle)
    report = render_report(bundle)
    (directory / "sql_analysis_notes.md").write_text(report, encoding="utf-8")
    latest = root / "reports" / "sql_analysis_notes.md"
    temporary = latest.with_name(f".sql_analysis_notes_{run_id}.tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(latest)
    save_json(root / "reports" / "latest_sql_analysis.json", {
        "analysis_run_id": run_id, "status": bundle["status"],
        "directory": directory.relative_to(root).as_posix(),
    })
    print(f"SQL 分析报告已保存：{latest}\n历史归档：{directory}\n验收状态：{bundle['status']}")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="models/latest_baseline_run.json")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--model-a-key", default="tfidf_lr")
    parser.add_argument("--model-b-key", default="majority")
    parser.add_argument("--index-category", default="手机")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-index", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.repeats <= 30:
        parser.error("--repeats must be between 2 and 30")
    with connect_db() as conn:
        bundle = export_report(
            conn, ROOT / args.manifest, args.split, index_experiment=not args.skip_index,
            repeats=args.repeats, category=args.index_category,
            model_keys=(args.model_a_key, args.model_b_key))
    if bundle["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
