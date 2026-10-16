# Guía de Reproducción del Entorno

Este documento es la referencia canónica para configurar el entorno de desarrollo
desde cero. Tiempo estimado: 15–20 minutos en conexión estándar.

## Requisitos Previos

- **conda** >= 23.x o **mamba** (recomendado para resolución de dependencias más rápida)
  - Instalar: https://docs.conda.io/projects/miniconda/en/latest/
- **git** >= 2.40
- Credenciales FRED API: https://fred.stlouisfed.org/docs/api/api_key.html
- Credenciales Kaggle API: https://www.kaggle.com/settings → API → Create New Token

## Pasos de Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/FerF17/mad_disertacion.git
cd mad_disertacion
```

### 2. Crear el entorno conda

```bash
# Con conda:
make setup

# Con mamba (resolución más rápida, recomendado):
mamba env create -f environment.yml
```

Activar el entorno:

```bash
conda activate hierarchical-forecasting
```

### 3. Configurar variables de entorno

```bash
cp .env.example .env
```

Editar `.env` con un editor de texto y completar:
- `FRED_API_KEY`: clave de la FRED API
- `KAGGLE_USERNAME` y `KAGGLE_KEY`: credenciales de Kaggle

**Nota de seguridad:** El archivo `.env` está en `.gitignore`. Nunca lo commitees.

### 4. Verificar la instalación

```bash
make check-env
```

Salida esperada: versiones de todas las librerías clave sin errores.

### 5. Ejecutar la suite de tests

```bash
make test
```

Todos los tests deben pasar con cobertura ≥ 80%.

## Configuración para Servidor Cloud Universitario (GPU)

> Esta sección cubre solo cómo habilitar la GPU. Para la guía completa de cómo
> ejecutar el pipeline completo (M5 entero, no el subset `--dev`) en el
> servidor universitario — setup, `tmux`/`nohup`/SLURM, empaquetado de
> resultados e importación de vuelta al repo local — ver
> [docs/SERVIDOR.md](docs/SERVIDOR.md).

`environment.yml` instala `torch==2.13.0` por **pip** en su build de CPU (no
usa el paquete conda `pytorch` ni `cpuonly`). En el servidor, con el entorno ya
creado, se reinstala `torch` con la build CUDA que corresponda.
`make server-setup` (`scripts/server/setup_env.sh`) detecta la GPU con
`nvidia-smi` e imprime el comando exacto:

```bash
# Verificar la versión CUDA del servidor:
nvidia-smi

# Reinstalar torch con soporte CUDA (misma versión fijada en environment.yml):
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.x
# pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu118 # CUDA 11.x

# Comprobar (esperado en el servidor: True NVIDIA H200):
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Solución de Problemas Comunes

**Versión de `numpy` distinta de la fijada**
→ El entorno fija `numpy==2.4.6` (junto con pandas 2.3.3, polars 1.43.2 y el resto del
  stack, compatibles con numpy 2.x). Comprobar con
  `python -c "import numpy; print(numpy.__version__)"`.
→ Si difiere (p. ej. tras un `pip install` manual), recrear el entorno con
  `make update-env` en lugar de forzar otra versión de numpy a mano.

**Error: `FRED_API_KEY not set`**
→ Verificar que el archivo `.env` existe y contiene la key.
→ El módulo `src/config.py` carga `.env` automáticamente.

