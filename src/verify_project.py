"""Re-run project acceptance and save inspectable evidence. No training is performed."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from import_data import ROOT, connect_db
from model_runtime import artifact_sha256


def write_summary(record, manifest, directory):
    """Write the human-readable result from this run's evidence, including failures."""
    relative = directory.relative_to(ROOT / "reports").as_posix()
    lines = ["# 项目验收记录", "",
        f"生成时间：{record['generated_at']}。总体状态：**{record['status']}**。", "",
        f"数据版本：`{manifest['data_version']}`；模型运行：`{manifest['run_id']}`。",
        f"Python：{record['python']}；[完整验收 JSON]({relative}/acceptance.json)。", "",
        "## 检查结果", "", "| 检查 | 状态 | 实测耗时 / 日志 |", "| --- | --- | --- |"]
    for row in record["checks"]:
        log = (f"{row['seconds']:.1f} 秒 / [日志]({relative}/{row['check']}.log)"
               if "seconds" in row else "—")
        lines.append(f"| {row['check']} | {row['status']} | {log} |")
    xml = directory / "tests.xml"
    if xml.exists():
        suites = list(ET.parse(xml).getroot().iter("testsuite"))
        totals = {k: sum(int(s.get(k, 0)) for s in suites)
                  for k in ("tests", "failures", "errors", "skipped")}
        lines.extend(["", f"测试报告：{totals['tests']} 项，失败 {totals['failures']}，"
                      f"错误 {totals['errors']}，跳过 {totals['skipped']}。"])
    lines.extend(["", "## 数据与重复运行", "",
        "| 表 | 运行前 | 运行后 |", "| --- | ---: | ---: |"])
    for table, before in record["before_counts"].items():
        lines.append(f"| {table} | {before:,} | {record['after_counts'][table]:,} |")
    lines.extend(["", f"训练集 {manifest['train_count']:,} 条；验证集 {manifest['validation_count']:,} 条。",
        "写入测试在独立 schema 的事务内执行并回滚；真实复核历史不写入测试记录。", "",
        "## 模型实测指标", "",
        "指标来自当前清单对应的评估文件，是否通过重算核对以本次检查结果为准。", "",
        "| 集合 | 模型 | 样本数 | Accuracy | Macro-F1 | 证据 |", "| --- | --- | ---: | ---: | ---: | --- |"])
    for split in ("validation", "test"):
        for model in manifest["models"]:
            metrics_path = ROOT / "reports" / f"{manifest['run_id']}_{split}" / f"{model['key']}_metrics.json"
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                link = metrics_path.relative_to(ROOT / "reports").as_posix()
                lines.append(f"| {split} | {model['key']} | {metrics['sample_count']:,} | "
                    f"{metrics['accuracy']:.6f} | {metrics['macro_f1']:.6f} | [JSON]({link}) |")
    bert = next((m for m in manifest["models"] if m["key"] == "bert"), None)
    if bert:
        p = bert["hyperparameters"]
        lines.extend(["", "## BERT 训练与选择", "",
            f"预训练模型：{p['pretrained_model']}；revision：`{p['revision']}`。",
            f"GPU：{p['gpu']}；{p['epochs']} 轮，batch size {p['batch_size']}，"
            f"最长 {p['max_length']} token，学习率 {p['learning_rate']}。",
            f"按验证集 Macro-F1 选择第 {p['selected_epoch']} 轮；训练及重载核对用时 "
            f"{p['elapsed_seconds']/60:.1f} 分钟（不包含首次下载）。", "",
            "| 轮次 | 训练损失 | 验证集 Macro-F1 | 累计秒数 |", "| --- | ---: | ---: | ---: |"])
        for row in manifest["bert_training_history"]:
            lines.append(f"| {row['epoch']} | {row['train_loss']:.6f} | "
                         f"{row['validation_macro_f1']:.6f} | {row['elapsed_seconds']:.1f} |")
    lines.extend(["", "## 成果入口与范围", "",
        "- [SQL 核对、模型比较、复核候选与索引实测](sql_analysis_notes.md)。",
        "- [数据库关系图与流程](../docs/architecture.md)、[演示路线](../docs/demo_guide.md)。",
        "- [真实页面截图](../docs/images/)。页面写入逻辑由隔离事务测试覆盖。", "",
        "本次核验当前机器上的重复导入、清洗复现、模型重载、预测幂等性、数据库约束及页面流程。"
        "未进行全新操作系统安装演练，也未重新训练传统模型的全部候选参数。",
        "BERT 的检查点选择只使用验证集；测试集用于最终评估，不用于调参。概率未做校准，长文本会截断。"
        "类别比例与原标签仅代表这份语料；存在标签噪声的可能，不据此推断真实市场口碑。", ""])
    content = "\n".join(lines)
    # Every link above is relative to reports/; the archived copy is two levels below it.
    (directory / "acceptance_summary.md").write_text(content.replace("](", "](../../"), encoding="utf-8")
    (ROOT / "reports/acceptance_summary.md").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if not os.environ.get("PGPASSWORD"):
        raise RuntimeError("请先在本地 .env 配置 PGPASSWORD。验收脚本不交互索要密码。")
    manifest_path = ROOT / (args.manifest or (
        "models/latest_bert_run.json" if (ROOT / "models/latest_bert_run.json").exists()
        else "models/latest_baseline_run.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    directory = ROOT / "reports" / "acceptance" / now.strftime("%Y%m%dT%H%M%S")
    directory.mkdir(parents=True, exist_ok=False)
    relative_manifest = manifest_path.relative_to(ROOT).as_posix()
    tasks = [
        ("tests", ["-m", "pytest", "-q", "--run-integration", f"--junitxml={directory/'tests.xml'}"]),
        ("dependencies", ["-m", "pip", "check"]),
        ("types", ["-m", "ty", "check", "--python", sys.executable, "streamlit_app.py",
                   "src/annotation_service.py", "src/model_runtime.py", "src/train_bert.py",
                   "src/evaluate.py", "src/verify_project.py", "--output-format", "concise"]),
        ("import_idempotency", ["src/import_data.py"]),
        ("cleaning_reproducibility", ["src/prepare_data.py"]),
        ("validation_evaluation", ["src/evaluate.py", "--manifest", relative_manifest, "--split", "validation"]),
        ("test_evaluation", ["src/evaluate.py", "--manifest", relative_manifest, "--split", "test"]),
    ]
    keys = ("bert", "tfidf_lr") if any(x["key"] == "bert" for x in manifest["models"]) else ("tfidf_lr", "majority")
    tasks.append(("sql_report", ["src/export_sql_report.py", "--manifest", relative_manifest,
                                "--model-a-key", keys[0], "--model-b-key", keys[1]]))
    results = []
    def counts():
        with connect_db() as conn:
            return {t: conn.execute(f"SELECT count(*) FROM public.{t}").fetchone()[0]
                    for t in ("raw_reviews", "reviews", "predictions", "annotations")}
    before = counts()
    for name, arguments in tasks:
        print(f"Checking {name} ...", flush=True)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, *arguments], cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        (directory / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        results.append({"check": name, "exit_code": result.returncode,
                        "status": "PASS" if result.returncode == 0 else "FAIL",
                        "seconds": round(time.perf_counter() - started, 3)})
        if result.returncode:
            print(f"FAILED: see {directory / (name+'.log')}", flush=True)
            break
    after = counts()
    unchanged = before == after
    results.append({"check": "business_row_counts_unchanged", "status": "PASS" if unchanged else "FAIL"})
    for model in manifest["models"]:
        matched = artifact_sha256(ROOT / model["model_path"]) == model["file_sha256"]
        results.append({"check": "artifact_hash_" + model["key"], "status": "PASS" if matched else "FAIL"})
    with connect_db() as conn:
        leftovers = conn.execute("SELECT count(*) FROM pg_namespace WHERE nspname LIKE 'efa_acceptance_%'").fetchone()[0]
    results.append({"check": "isolated_test_schemas_removed", "status": "PASS" if leftovers == 0 else "FAIL"})
    record = {"generated_at": now.isoformat(), "python": platform.python_version(),
              "manifest": relative_manifest, "before_counts": before, "after_counts": after,
              "checks": results, "status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"}
    content = json.dumps(record, ensure_ascii=False, indent=2)
    (directory / "acceptance.json").write_text(content, encoding="utf-8")
    (ROOT / "reports/acceptance/latest.json").write_text(content, encoding="utf-8")
    write_summary(record, manifest, directory)
    print(f"Acceptance {record['status']}: {directory}", flush=True)
    if record["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
