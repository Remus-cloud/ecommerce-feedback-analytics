"""Verified local inference for sklearn and Hugging Face model artifacts."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import sklearn


def artifact_sha256(path):
    path = Path(path)
    if path.is_file():
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("模型目录为空。")
    digest = hashlib.sha256()
    for file in files:
        if file.is_symlink():
            raise ValueError("模型目录不能包含符号链接。")
        digest.update(file.relative_to(path).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(artifact_sha256(file)))
    return digest.hexdigest()


def artifact_stamp(path):
    path = Path(path)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(files))


class BertPredictor:
    classes_ = np.array([0, 1])

    def __init__(self, path, max_length=128, batch_size=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True).to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size

    def predict_proba(self, texts):
        import torch
        texts = list(texts)
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                encoded = self.tokenizer(texts[start:start+self.batch_size],
                    padding=True, truncation=True, max_length=self.max_length,
                    return_tensors="pt").to(self.device)
                logits = self.model(**encoded).logits.float()
                batches.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(batches) if batches else np.empty((0, 2))

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


def load_registered_model(path, params, algorithm):
    if artifact_sha256(path) != params["file_sha256"]:
        raise ValueError("模型文件与数据库登记的哈希不一致。")
    if algorithm == "bert_sequence_classifier":
        return BertPredictor(path, params["max_length"])
    if params["sklearn_version"] != sklearn.__version__:
        raise ValueError("当前 scikit-learn 版本与训练时不一致。")
    return joblib.load(path)
