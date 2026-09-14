"""
Script de descarga y verificación del M5 Walmart Dataset.

Fuente primaria:
    Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy
    competition: Results, findings, and conclusions. *International Journal of
    Forecasting*, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Uso:
    python src/data/download_m5.py              # verifica o descarga
    python src/data/download_m5.py --check-only # solo verifica integridad
    python src/data/download_m5.py --force      # fuerza re-descarga
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import zipfile
from pathlib import Path

from src.config import KAGGLE_KEY, KAGGLE_USERNAME, RAW_M5_DIR

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ──────────────────────────────────────────────────────────────
# Las rutas y credenciales vienen de src.config, único punto del codebase que
# lee variables de entorno. Antes este módulo llamaba a load_dotenv por su
# cuenta y definía su propio PROJECT_ROOT, con lo que un cambio de DATA_DIR en
# .env — el caso del NFS universitario — solo surtía efecto en la mitad de los
# módulos.
KAGGLE_COMPETITION = "m5-forecasting-accuracy"

M5_EXPECTED_FILES: dict[str, int] = {
    "sales_train_validation.csv": 50_000_000,
    "sales_train_evaluation.csv": 50_000_000,
    "sell_prices.csv": 50_000_000,
    "calendar.csv": 10_000,
    "sample_submission.csv": 10_000,
}


# ─── Funciones privadas ───────────────────────────────────────────────────────


def _setup_kaggle_credentials() -> None:
    """Configura las credenciales de Kaggle leyendo desde el archivo .env.

    Crea ~/.kaggle/kaggle.json con las credenciales necesarias para
    autenticarse en la API de Kaggle y aplica permisos restrictivos (600).

    Raises:
        EnvironmentError: si KAGGLE_USERNAME o KAGGLE_KEY no están definidas.
    """
    key = KAGGLE_KEY

    if not key:
        raise EnvironmentError(
            "La variable KAGGLE_KEY debe estar definida en .env. "
            "Obtener credenciales en: https://www.kaggle.com/settings → API"
        )

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    # Tokens KGAT_ usan Bearer auth via variable de entorno KAGGLE_API_TOKEN.
    # Eliminar kaggle.json viejo para evitar que la librería lo lea primero.
    if key.startswith("KGAT_"):
        old_json = kaggle_dir / "kaggle.json"
        if old_json.exists():
            old_json.unlink()
        os.environ["KAGGLE_API_TOKEN"] = key
        logger.info("Credenciales de Kaggle (KGAT_) configuradas via KAGGLE_API_TOKEN")
    else:
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text(json.dumps({"username": KAGGLE_USERNAME, "key": key}))
        kaggle_json.chmod(0o600)
        logger.info("Credenciales de Kaggle configuradas en %s", kaggle_json)


def _compute_md5(filepath: Path, chunk_size: int = 8192) -> str:
    """Calcula el hash MD5 de un archivo procesándolo en chunks.

    Lee el archivo en bloques para evitar cargar archivos grandes en memoria,
    lo que es esencial para los archivos CSV del M5 (>100 MB cada uno).

    Args:
        filepath: Ruta al archivo a verificar.
        chunk_size: Tamaño del bloque de lectura en bytes (por defecto 8 KB).

    Returns:
        Hash MD5 en formato hexadecimal (32 caracteres).
    """
    hasher = hashlib.md5()
    with filepath.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _save_checksums(files: list[Path]) -> dict[str, str]:
    """Calcula checksums MD5 de los archivos y los persiste en disco.

    Genera el archivo checksums_md5.txt en RAW_M5_DIR con una línea por
    archivo en el formato estándar compatible con md5sum(1):
        <hash>  <filename>

    Args:
        files: Lista de rutas a los archivos a verificar.

    Returns:
        Diccionario {nombre_archivo: md5_hex} con los checksums calculados.
    """
    checksums: dict[str, str] = {}

    for filepath in files:
        logger.info("Calculando MD5 para %s...", filepath.name)
        checksum = _compute_md5(filepath)
        checksums[filepath.name] = checksum

    checksum_file = RAW_M5_DIR / "checksums_md5.txt"
    lines = [f"{md5}  {name}\n" for name, md5 in checksums.items()]
    checksum_file.write_text("".join(lines))

    logger.info("Checksums guardados en %s", checksum_file)
    return checksums


# ─── Funciones públicas ───────────────────────────────────────────────────────


def verify_m5_integrity() -> bool:
    """Verifica la integridad del M5 dataset en dos niveles.

    Nivel 1: comprueba que cada archivo esperado existe y supera el tamaño
    mínimo definido en M5_EXPECTED_FILES.

    Nivel 2: si checksums_md5.txt existe, compara los MD5 actuales de cada
    archivo con los hashes almacenados como referencia.

    Returns:
        True si todos los checks pasan; False si alguno falla.
    """
    all_ok = True

    # Nivel 1 — existencia y tamaño mínimo
    for filename, min_size in M5_EXPECTED_FILES.items():
        filepath = RAW_M5_DIR / filename
        if not filepath.exists():
            logger.warning("FALLO | %s — archivo no encontrado", filename)
            all_ok = False
            continue

        actual_size = filepath.stat().st_size
        if actual_size < min_size:
            logger.warning(
                "FALLO | %s — tamaño insuficiente: %d bytes (mínimo %d)",
                filename,
                actual_size,
                min_size,
            )
            all_ok = False
        else:
            logger.info("OK    | %s — %.1f MB", filename, actual_size / 1_048_576)

    if not all_ok:
        return False

    # Nivel 2 — comparación de checksums si el archivo de referencia existe
    checksum_file = RAW_M5_DIR / "checksums_md5.txt"
    if not checksum_file.exists():
        logger.info("checksums_md5.txt no encontrado — omitiendo verificación MD5")
        return True

    stored: dict[str, str] = {}
    for line in checksum_file.read_text().splitlines():
        if line.strip():
            parts = line.split(None, 1)
            if len(parts) == 2:
                stored[parts[1].strip()] = parts[0].strip()

    for filename in M5_EXPECTED_FILES:
        if filename not in stored:
            continue
        current_md5 = _compute_md5(RAW_M5_DIR / filename)
        if current_md5 != stored[filename]:
            logger.warning("FALLO | %s — MD5 no coincide con referencia", filename)
            all_ok = False
        else:
            logger.info("OK    | %s — MD5 verificado", filename)

    return all_ok


def download_m5(force: bool = False) -> bool:
    """Descarga el M5 dataset desde Kaggle de forma idempotente.

    Si force=False y los archivos ya existen con integridad verificada,
    omite la descarga y retorna True inmediatamente.

    El proceso de descarga comprende:
        1. Configuración de credenciales de Kaggle.
        2. Descarga del ZIP de la competición.
        3. Descompresión en RAW_M5_DIR.
        4. Eliminación del ZIP para liberar espacio.
        5. Cálculo y guardado de checksums MD5.
        6. Verificación de integridad final.

    Args:
        force: Si True, re-descarga aunque los archivos ya existan.

    Returns:
        True si el dataset está disponible y con integridad verificada.

    Raises:
        RuntimeError: si la verificación de integridad falla tras la descarga.
    """
    if not force and verify_m5_integrity():
        logger.info("M5 dataset ya descargado y verificado — omitiendo descarga.")
        return True

    logger.info("Iniciando descarga del M5 dataset desde Kaggle...")
    _setup_kaggle_credentials()

    # Importar después de crear kaggle.json para que la API lo encuentre
    import kaggle  # noqa: PLC0415

    RAW_M5_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Descargando competición '%s'...", KAGGLE_COMPETITION)
    kaggle.api.competition_download_files(
        KAGGLE_COMPETITION,
        path=str(RAW_M5_DIR),
        quiet=False,
    )

    zip_path = RAW_M5_DIR / f"{KAGGLE_COMPETITION}.zip"
    if not zip_path.exists():
        # Kaggle a veces nombra el archivo diferente; buscar cualquier ZIP
        zips = list(RAW_M5_DIR.glob("*.zip"))
        if not zips:
            raise RuntimeError("No se encontró el archivo ZIP descargado de Kaggle.")
        zip_path = zips[0]

    logger.info("Descomprimiendo %s...", zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_M5_DIR)

    zip_path.unlink()
    logger.info("ZIP eliminado para liberar espacio.")

    downloaded_files = [RAW_M5_DIR / name for name in M5_EXPECTED_FILES]
    _save_checksums(downloaded_files)

    if not verify_m5_integrity():
        raise RuntimeError(
            "La verificación de integridad falló tras la descarga. "
            "Ejecutar 'python src/data/download_m5.py --force' para reintentar."
        )

    logger.info("M5 dataset descargado y verificado exitosamente.")
    return True


def print_summary() -> None:
    """Imprime una tabla con el estado actual de los archivos del M5 dataset.

    Muestra nombre, tamaño en MB y estado de cada archivo esperado,
    más el total acumulado y la ruta absoluta del directorio.
    """
    print("\n" + "═" * 70)
    print("  M5 WALMART DATASET — RESUMEN")
    print("═" * 70)
    print(f"  {'Archivo':<35} {'Tamaño':>10}   {'Estado'}")
    print("─" * 70)

    total_mb = 0.0
    for filename in M5_EXPECTED_FILES:
        filepath = RAW_M5_DIR / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / 1_048_576
            total_mb += size_mb
            status = "✓"
            size_str = f"{size_mb:>8.1f} MB"
        else:
            status = "✗"
            size_str = f"{'—':>8}"

        print(f"  {filename:<35} {size_str}   {status}")

    print("─" * 70)
    print(f"  {'TOTAL':<35} {total_mb:>8.1f} MB")
    print(f"\n  Directorio: {RAW_M5_DIR.resolve()}")
    print("═" * 70 + "\n")


def main() -> None:
    """Punto de entrada CLI del script de descarga del M5 dataset."""
    parser = argparse.ArgumentParser(
        description="Descarga y verifica el M5 Walmart Dataset desde Kaggle.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Solo verifica la integridad del dataset sin descargar.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la re-descarga aunque los archivos ya existan.",
    )
    args = parser.parse_args()

    try:
        if args.check_only:
            logger.info("Modo verificación — no se realizará descarga.")
            ok = verify_m5_integrity()
            print_summary()
            if not ok:
                logger.error("Verificación de integridad fallida.")
                sys.exit(1)
            logger.info("Verificación completada exitosamente.")
        else:
            ok = download_m5(force=args.force)
            print_summary()
            if not ok:
                sys.exit(1)
    except EnvironmentError as exc:
        logger.error("Error de configuración: %s", exc)
        sys.exit(1)
    except RuntimeError as exc:
        logger.error("Error en la descarga: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
