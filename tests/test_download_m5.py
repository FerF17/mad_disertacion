"""
Tests del script de descarga del M5 (src/data/download_m5.py).

Este módulo era uno de los dos que `pyproject.toml` excluía del cómputo de
cobertura "porque requiere el dataset real". La exclusión era innecesaria: la
descarga se puede mockear y todo lo demás — verificación en dos niveles,
checksums, idempotencia, descompresión — se ejercita sobre archivos sintéticos
que imitan la estructura del M5 sin sus 476 MB.

Lo que estos tests protegen es la barrera de integridad. Si `verify_m5_integrity`
aceptara un archivo truncado o un MD5 que no coincide, todo el pipeline se
construiría sobre datos corruptos sin que nada avisara.
"""

import hashlib
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.data import download_m5 as dm5

# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def m5_dir(tmp_path, monkeypatch):
    """Directorio M5 sintético con los 5 archivos esperados a tamaño válido."""
    target = tmp_path / "m5"
    target.mkdir()
    for filename, min_size in dm5.M5_EXPECTED_FILES.items():
        # Un byte por encima del mínimo: suficiente para pasar el nivel 1 sin
        # escribir los 476 MB reales.
        (target / filename).write_bytes(b"x" * (min_size + 1))
    monkeypatch.setattr(dm5, "RAW_M5_DIR", target)
    return target


# ─── Cálculo de checksums ─────────────────────────────────────────────────────


class TestChecksums:
    def test_md5_matches_reference_implementation(self, tmp_path: Path):
        content = b"M5 Walmart Dataset test content"
        target = tmp_path / "test.bin"
        target.write_bytes(content)
        assert dm5._compute_md5(target) == hashlib.md5(content).hexdigest()

    def test_md5_is_chunk_size_independent(self, tmp_path: Path):
        """El troceado existe para no cargar 194 MB en memoria, no debe alterar el hash."""
        target = tmp_path / "grande.bin"
        target.write_bytes(b"abc" * 10_000)
        assert dm5._compute_md5(target, chunk_size=7) == dm5._compute_md5(
            target, chunk_size=65536
        )

    def test_saved_file_uses_md5sum_format(self, m5_dir):
        """El formato `<hash>  <archivo>` permite verificar con md5sum(1)."""
        files = [m5_dir / name for name in dm5.M5_EXPECTED_FILES]
        checksums = dm5._save_checksums(files)

        lines = (m5_dir / "checksums_md5.txt").read_text().splitlines()
        assert len(lines) == len(files)
        for line in lines:
            digest, name = line.split(None, 1)
            assert len(digest) == 32
            assert checksums[name.strip()] == digest


# ─── Verificación de integridad ───────────────────────────────────────────────


class TestVerifyIntegrity:
    def test_empty_directory_fails(self, tmp_path, monkeypatch):
        monkeypatch.setattr(dm5, "RAW_M5_DIR", tmp_path)
        assert dm5.verify_m5_integrity() is False

    def test_complete_directory_passes(self, m5_dir):
        assert dm5.verify_m5_integrity() is True

    def test_truncated_file_fails(self, m5_dir):
        """Una descarga interrumpida deja un archivo corto: debe detectarse.

        Es el modo de fallo más probable en una red universitaria, y el que
        pasaría inadvertido si solo se comprobara la existencia del archivo.
        """
        target = next(iter(dm5.M5_EXPECTED_FILES))
        (m5_dir / target).write_bytes(b"x" * 10)
        assert dm5.verify_m5_integrity() is False

    def test_missing_single_file_fails(self, m5_dir):
        (m5_dir / "calendar.csv").unlink()
        assert dm5.verify_m5_integrity() is False

    def test_passes_without_checksum_file(self, m5_dir):
        """Sin fichero de referencia el nivel 2 se omite, no falla."""
        assert not (m5_dir / "checksums_md5.txt").exists()
        assert dm5.verify_m5_integrity() is True

    def test_corrupted_content_fails_checksum_level(self, m5_dir):
        """Contenido alterado del mismo tamaño: solo el MD5 lo detecta.

        Nivel 1 mira tamaños y no vería este caso; es exactamente para esto
        que existe el nivel 2.
        """
        dm5._save_checksums([m5_dir / name for name in dm5.M5_EXPECTED_FILES])
        target = m5_dir / "calendar.csv"
        size = target.stat().st_size
        target.write_bytes(b"y" * size)

        assert dm5.verify_m5_integrity() is False

    def test_intact_content_passes_checksum_level(self, m5_dir):
        dm5._save_checksums([m5_dir / name for name in dm5.M5_EXPECTED_FILES])
        assert dm5.verify_m5_integrity() is True

    def test_malformed_checksum_lines_are_ignored(self, m5_dir):
        """Un fichero de checksums a medio escribir no debe reventar el parseo."""
        (m5_dir / "checksums_md5.txt").write_text("\n\nbasura-sin-formato\n\n")
        assert dm5.verify_m5_integrity() is True


# ─── Credenciales ─────────────────────────────────────────────────────────────


class TestCredentials:
    def test_missing_key_raises_with_signup_url(self, monkeypatch):
        monkeypatch.setattr(dm5, "KAGGLE_KEY", None)
        with pytest.raises(EnvironmentError, match="kaggle.com/settings"):
            dm5._setup_kaggle_credentials()

    def test_classic_key_writes_kaggle_json(self, tmp_path, monkeypatch):
        monkeypatch.setattr(dm5, "KAGGLE_KEY", "clave-clasica")
        monkeypatch.setattr(dm5, "KAGGLE_USERNAME", "usuario")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        dm5._setup_kaggle_credentials()

        payload = json.loads((tmp_path / ".kaggle" / "kaggle.json").read_text())
        assert payload == {"username": "usuario", "key": "clave-clasica"}

    def test_bearer_token_removes_stale_kaggle_json(self, tmp_path, monkeypatch):
        """Los tokens KGAT_ usan cabecera Bearer, no kaggle.json.

        Si el JSON viejo sobrevive, la librería lo lee primero y la
        autenticación falla con un error que no menciona la causa.
        """
        monkeypatch.setattr(dm5, "KAGGLE_KEY", "KGAT_token")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        stale = tmp_path / ".kaggle"
        stale.mkdir()
        (stale / "kaggle.json").write_text("{}")

        with patch.dict("os.environ", {}, clear=False):
            dm5._setup_kaggle_credentials()
            assert not (stale / "kaggle.json").exists()

    def test_credentials_come_from_config_not_environ(self, m5_dir, monkeypatch):
        """El módulo lee de src.config; ya no llama a load_dotenv por su cuenta.

        Antes definía su propio PROJECT_ROOT y releía .env, con lo que un
        cambio de DATA_DIR — el caso del NFS universitario — solo surtía
        efecto en la mitad de los módulos.
        """
        monkeypatch.setattr(dm5, "KAGGLE_KEY", None)
        monkeypatch.setenv("KAGGLE_KEY", "definida-solo-en-el-entorno")
        with pytest.raises(EnvironmentError):
            dm5._setup_kaggle_credentials()


# ─── Descarga ─────────────────────────────────────────────────────────────────


class TestDownload:
    def test_is_idempotent_when_data_is_intact(self, m5_dir):
        with patch.object(dm5, "_setup_kaggle_credentials") as creds:
            assert dm5.download_m5(force=False) is True
        creds.assert_not_called()

    def test_force_downloads_extracts_and_checksums(self, m5_dir, monkeypatch):
        """Camino completo de descarga con la API de Kaggle simulada."""
        payload = {
            name: b"z" * (size + 1) for name, size in dm5.M5_EXPECTED_FILES.items()
        }

        def fake_download(competition, path, quiet):
            archive = Path(path) / f"{competition}.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                for name, blob in payload.items():
                    zf.writestr(name, blob)

        fake_kaggle = type(
            "FakeKaggle",
            (),
            {
                "api": type(
                    "Api",
                    (),
                    {"competition_download_files": staticmethod(fake_download)},
                )()
            },
        )
        monkeypatch.setitem(__import__("sys").modules, "kaggle", fake_kaggle)
        monkeypatch.setattr(dm5, "_setup_kaggle_credentials", lambda: None)

        for existing in m5_dir.iterdir():
            existing.unlink()

        assert dm5.download_m5(force=True) is True
        assert (m5_dir / "calendar.csv").exists()
        assert (m5_dir / "checksums_md5.txt").exists()
        assert not list(m5_dir.glob("*.zip")), "el ZIP debe borrarse tras extraer"

    def test_missing_zip_raises(self, m5_dir, monkeypatch):
        fake_kaggle = type(
            "FakeKaggle",
            (),
            {
                "api": type(
                    "Api",
                    (),
                    {"competition_download_files": staticmethod(lambda **kw: None)},
                )()
            },
        )
        monkeypatch.setitem(__import__("sys").modules, "kaggle", fake_kaggle)
        monkeypatch.setattr(dm5, "_setup_kaggle_credentials", lambda: None)
        monkeypatch.setattr(
            fake_kaggle.api, "competition_download_files", lambda *a, **k: None
        )

        for existing in m5_dir.iterdir():
            existing.unlink()

        with pytest.raises(RuntimeError, match="ZIP"):
            dm5.download_m5(force=True)


# ─── Resumen ──────────────────────────────────────────────────────────────────


class TestPrintSummary:
    def test_reports_present_and_missing_files(self, m5_dir, capsys):
        (m5_dir / "calendar.csv").unlink()
        dm5.print_summary()
        out = capsys.readouterr().out
        assert "sales_train_evaluation.csv" in out
        assert "✗" in out and "✓" in out
