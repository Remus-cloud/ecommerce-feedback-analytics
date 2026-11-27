"""Fine-tune Chinese BERT on train only; choose checkpoint on validation Macro-F1."""
import argparse
import copy
import json
import os
import random
import time
import uuid
from datetime import datetime, timezone

from import_data import ROOT, connect_db

# Keep downloaded weights on the project drive.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import transformers
from huggingface_hub import model_info, snapshot_download
from psycopg.types.json import Jsonb
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from model_runtime import artifact_sha256, BertPredictor
from train_baseline import load_reviews, save_json

MODEL_ID = "google-bert/bert-base-chinese"


def encode(tokenizer, frame, max_length):
    encoded = tokenizer(frame.cleaned_text.tolist(), padding="max_length", truncation=True,
                        max_length=max_length, return_tensors="pt")
    return TensorDataset(encoded["input_ids"], encoded["attention_mask"],
                         encoded["token_type_ids"], torch.tensor(frame.original_label.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-manifest", default="models/latest_baseline_run.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 10 or args.batch_size < 1 or not 8 <= args.max_length <= 512:
        parser.error("Invalid epoch, batch-size or max-length setting")
    if not torch.cuda.is_available():
        raise RuntimeError("本训练入口要求可用 CUDA GPU；请先核验 PyTorch CUDA 安装。")
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    baseline_path = ROOT / args.baseline_manifest
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    version = baseline["data_version"]
    with connect_db() as conn:
        if conn.execute("""SELECT 1 FROM public.reviews WHERE data_version=%s
            GROUP BY text_hash HAVING count(DISTINCT dataset_split)>1 LIMIT 1""", (version,)).fetchone():
            raise RuntimeError("检测到跨集合文本泄漏。")
        train = load_reviews(conn, version, "train")
        validation = load_reviews(conn, version, "validation")
    if len(train) != baseline["train_count"] or len(validation) != baseline["validation_count"]:
        raise ValueError("训练清单与当前数据划分不一致。")
    revision = model_info(MODEL_ID).sha
    print(f"Downloading {MODEL_ID} revision={revision}", flush=True)
    snapshot = snapshot_download(MODEL_ID, revision=revision,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "vocab.txt", "special_tokens_map.json", "model.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(snapshot,
        num_labels=2, use_safetensors=True, local_files_only=True,
        id2label={0: "negative", 1: "positive"}, label2id={"negative": 0, "positive": 1})
    model.to("cuda")
    training_data = encode(tokenizer, train, args.max_length)
    validation_data = encode(tokenizer, validation, args.max_length)
    train_loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=True)
    val_loader = DataLoader(validation_data, batch_size=args.batch_size*2,
                          shuffle=False, num_workers=0, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader)*args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*0.1), total_steps)
    use_bf16 = torch.cuda.is_bf16_supported()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_bert_" + uuid.uuid4().hex[:8]
    model_dir = ROOT / "models" / run_id / "bert"
    model_dir.mkdir(parents=True, exist_ok=False)
    report_dir = ROOT / "reports" / run_id
    report_dir.mkdir(parents=True)
    best_score, best_epoch = -1.0, 0
    history = []
    started = time.perf_counter()
    print(f"GPU={torch.cuda.get_device_name(0)} train={len(train)} validation={len(validation)} "
          f"steps={total_steps} bf16={use_bf16}", flush=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        for step, batch in enumerate(train_loader, 1):
            ids, mask, token_types, labels = [t.to("cuda", non_blocking=True) for t in batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(input_ids=ids, attention_mask=mask,
                             token_type_ids=token_types, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                      f"loss={np.mean(losses[-100:]):.4f} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        model.eval()
        predicted = []
        with torch.inference_mode():
            for batch in val_loader:
                ids, mask, token_types, _ = [t.to("cuda", non_blocking=True) for t in batch]
                logits = model(input_ids=ids, attention_mask=mask, token_type_ids=token_types).logits
                predicted.extend(logits.argmax(-1).cpu().tolist())
        score = float(f1_score(validation.original_label, predicted, labels=[0, 1],
                               average="macro", zero_division=0))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "validation_macro_f1": score, "elapsed_seconds": time.perf_counter()-started}
        history.append(row)
        save_json(report_dir / "training_history.json", history)
        print(f"epoch={epoch} validation_macro_f1={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            model.save_pretrained(model_dir, safe_serialization=True)
            tokenizer.save_pretrained(model_dir)
    del model, optimizer
    torch.cuda.empty_cache()
    # Reopen saved weights, and ensure the selected checkpoint reproduces validation decisions.
    restored = BertPredictor(model_dir, args.max_length, args.batch_size*2)
    reloaded_score = float(f1_score(validation.original_label,
        restored.predict(validation.cleaned_text), labels=[0, 1], average="macro", zero_division=0))
    if abs(reloaded_score - best_score) > 1e-12:
        raise RuntimeError("重新加载的最佳模型未复现验证集 Macro-F1。")
    params = {
        "pretrained_model": MODEL_ID, "revision": revision,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "seed": seed, "epochs": args.epochs, "selected_epoch": best_epoch,
        "batch_size": args.batch_size, "max_length": args.max_length,
        "learning_rate": args.learning_rate, "weight_decay": 0.01,
        "fit_split": "train", "selection_split": "validation", "bf16_training": use_bf16,
        "gpu": torch.cuda.get_device_name(0), "validation_macro_f1": best_score,
        "inference_precision": "float32", "normalization": "NFKC_and_whitespace",
        "elapsed_seconds": time.perf_counter()-started,
        "reloaded_validation_macro_f1": reloaded_score,
    }
    save_json(model_dir / "training_config.json", params)
    params["file_sha256"] = artifact_sha256(model_dir)
    name = "bert_" + run_id
    relative_path = model_dir.relative_to(ROOT).as_posix()
    with connect_db() as conn:
        model_id = conn.execute("""INSERT INTO public.model_versions
            (version_name,algorithm,hyperparameters,data_version,model_path)
            VALUES (%s,%s,%s,%s,%s) RETURNING model_id""",
            (name, "bert_sequence_classifier", Jsonb(params), version, relative_path)).fetchone()[0]
    item = {"key": "bert", "algorithm": "bert_sequence_classifier", "version_name": name,
            "model_path": relative_path, "model_id": model_id,
            "file_sha256": params["file_sha256"], "hyperparameters": params}
    manifest = copy.deepcopy(baseline)
    manifest.update(run_id=run_id, baseline_run_id=baseline["run_id"],
                    models=[item] + baseline["models"], bert_training_history=history)
    save_json(model_dir.parent / "manifest.json", manifest)
    save_json(ROOT / "models" / "latest_bert_run.json", manifest)
    print(f"BERT registered: {name}\nManifest: {model_dir.parent/'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
