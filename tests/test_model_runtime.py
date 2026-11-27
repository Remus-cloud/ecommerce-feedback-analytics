import hashlib

import pytest

from model_runtime import artifact_sha256, load_registered_model


def test_single_file_digest_is_compatible_with_existing_models(tmp_path):
    file = tmp_path / "model.joblib"
    file.write_bytes(b"example model")
    assert artifact_sha256(file) == hashlib.sha256(b"example model").hexdigest()


def test_model_directory_hash_detects_tokenizer_changes(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    config = tmp_path / "tokenizer.json"
    config.write_text('{"vocab":"first"}')
    original = artifact_sha256(tmp_path)
    assert artifact_sha256(tmp_path) == original
    config.write_text('{"vocab":"second"}')
    assert artifact_sha256(tmp_path) != original


def test_tampered_model_is_rejected_before_deserialization(tmp_path):
    file = tmp_path / "model.joblib"
    file.write_bytes(b"not a valid pickle")
    with pytest.raises(ValueError, match="哈希"):
        load_registered_model(file, {"file_sha256": "0"*64}, "tfidf_logistic_regression")
