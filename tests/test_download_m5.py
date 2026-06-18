"""Tests unitarios para src/data/download_m5.py."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from src.data.download_m5 import (
    _compute_md5,
    _setup_kaggle_credentials,
    download_m5,
    verify_m5_integrity,
)


def test_compute_md5_consistency(tmp_path: Path) -> None:
    """Verifica que _compute_md5 produce el hash correcto para contenido conocido."""
    content = b"M5 Walmart Dataset test content"
    test_file = tmp_path / "test.bin"
    test_file.write_bytes(content)

    expected = hashlib.md5(content).hexdigest()
    actual = _compute_md5(test_file)

    assert actual == expected


def test_verify_m5_integrity_missing_files(tmp_path: Path) -> None:
    """Verifica que verify_m5_integrity retorna False con directorio vacío."""
    with patch("src.data.download_m5.RAW_M5_DIR", tmp_path):
        result = verify_m5_integrity()

    assert result is False


def test_setup_kaggle_credentials_missing_env(tmp_path: Path) -> None:
    """Verifica que _setup_kaggle_credentials lanza EnvironmentError sin variables."""
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("src.data.download_m5.PROJECT_ROOT", tmp_path),
    ):
        # Asegurar que no hay .env que pueda cargar variables reales
        with pytest.raises(EnvironmentError, match="KAGGLE_USERNAME"):
            _setup_kaggle_credentials()


def test_download_m5_idempotent() -> None:
    """Verifica que download_m5(force=False) no llama kaggle.api si dataset existe."""
    with (
        patch(
            "src.data.download_m5.verify_m5_integrity", return_value=True
        ) as mock_verify,
        patch("src.data.download_m5._setup_kaggle_credentials") as mock_creds,
    ):
        result = download_m5(force=False)

    assert result is True
    mock_verify.assert_called_once()
    mock_creds.assert_not_called()
