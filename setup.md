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
git clone <URL-del-repositorio>
cd hierarchical-demand-forecasting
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

### 4. Instalar pre-commit hooks

```bash
make install-hooks
```

Esto instala los hooks y genera el archivo `.secrets.baseline` para la
detección de secretos.

### 5. Verificar la instalación

```bash
make check-env
```

Salida esperada: versiones de todas las librerías clave sin errores.

### 6. Ejecutar la suite de tests

```bash
make test
```

Todos los tests deben pasar con cobertura ≥ 80%.

## Configuración para Servidor Cloud Universitario (GPU)

En el servidor universitario, reemplazar `cpuonly` en `environment.yml` por el
meta-paquete correspondiente a la versión CUDA disponible:

```bash
# Verificar versión CUDA del servidor:
nvidia-smi

# Editar environment.yml: reemplazar 'cpuonly' por, e.g.:
# - pytorch-cuda=12.1   (para CUDA 12.1)
# - pytorch-cuda=11.8   (para CUDA 11.8)

# Recrear el entorno:
make update-env
```

## Solución de Problemas Comunes

**Error: `numpy` incompatible con `pytorch-forecasting`**
→ Verificar que `numpy < 2.0` está instalado: `python -c "import numpy; print(numpy.__version__)"`
→ Si es ≥ 2.0, ejecutar: `pip install "numpy>=1.26,<2.0"`

**Error: `FRED_API_KEY not set`**
→ Verificar que el archivo `.env` existe y contiene la key.
→ El módulo `src/config.py` carga `.env` automáticamente.

**Pre-commit hook `detect-secrets` falla**
→ Regenerar el baseline: `detect-secrets scan > .secrets.baseline`
→ Revisar que no hay secrets reales en el código.
