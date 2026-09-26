# Guía de ejecución en el servidor universitario

Guía práctica para correr el pipeline completo (S1-S3) en un servidor de la
universidad y traer los resultados de vuelta al repo local. Ver
`docs/PROJECT_REFERENCE.md` §11 ("Presupuesto de cómputo") para el detalle de
tiempos y memoria medidos.

## Prerrequisitos del servidor

- **RAM ≥ 64 GB.** El baseline LightGBM Config B extrapola a ~50-52 GB de pico
  sobre el M5 completo (medido en dev: 13,9 GB con 6,9 M filas → ~52 GB con
  25,9 M filas).
- **16 cores** (o los que estén disponibles — el statsforecast usa `n_jobs`).
- **GPU: solo necesaria para S4** (TFT Config A vs B, aún no implementado).
  El pipeline de datos y los baselines S1-S3 corren en CPU.
- conda o mamba instalado.
- Credenciales FRED y Kaggle (ya no se usa Census — esa fuente fue removida
  del alcance del proyecto).

## Paso a paso

### 1. Conectarse y clonar el repo

```bash
ssh usuario@servidor.universidad.edu
git clone <URL-del-repositorio> mad_disertacion
cd mad_disertacion
```

### 2. Copiar el `.env`

Desde la máquina LOCAL (no en el servidor, para no escribir credenciales por SSH):

```bash
scp .env usuario@servidor.universidad.edu:~/mad_disertacion/.env
```

Contenido mínimo necesario: `FRED_API_KEY`, `KAGGLE_USERNAME`, `KAGGLE_KEY`.
(No hace falta `CENSUS_API_KEY`: esa fuente ya no forma parte del proyecto.)

### 3. Preparar el entorno

```bash
bash scripts/server/setup_env.sh
```

Crea o actualiza el entorno conda `hierarchical-forecasting`, detecta GPU (si
la hay, imprime el comando exacto para reinstalar `torch` con soporte CUDA —
solo relevante para S4), verifica que `.env` tenga las credenciales
necesarias y reporta RAM/CPU con advertencia si la RAM es menor a 64 GB.

### 4. (Opcional) copiar `features_final/` en vez de reconstruirlo

Si ya se tiene `data/processed/features_final/` calculado en local (~2 GB) y
no cambió el código de features, es más rápido copiarlo que reconstruirlo:

```bash
# desde local:
scp -r data/processed/features_final usuario@servidor:~/mad_disertacion/data/processed/
```

Reconstruirlo desde cero (paso 5, `make features-all`) también es rápido
(minutos) si ya se tienen las credenciales de Kaggle y FRED del paso 2.

### 5. Ejecutar el pipeline

**Opción A — `tmux` (recomendado en una SSH box sin SLURM):**

```bash
tmux new -s baseline
bash scripts/server/run_pipeline.sh all
# Ctrl+B, D para desconectar la sesión sin matar el proceso
```

**Opción B — `nohup`:**

```bash
nohup bash scripts/server/run_pipeline.sh all > logs/nohup_pipeline.out 2>&1 &
disown
```

**Opción C — SLURM (si el servidor lo usa):**

```bash
sbatch scripts/server/slurm_job.sbatch all
squeue -u $USER
```

Etapas disponibles (`STAGE=all|data|features|baselines|check`):

| Etapa | Target de make equivalente |
|---|---|
| `data` | `make data etl-all` |
| `features` | `make features-all features-check` |
| `baselines` | `make baselines-all baselines-check` |
| `check` | `make etl-check features-check baselines-check` |
| `all` | las tres primeras, en orden, + empaquetado automático |

También vía `make`:

```bash
make server-run STAGE=baselines
```

### 6. Monitorear el progreso

```bash
tail -f logs/baselines_<timestamp>.log
cat logs/run_manifest.txt   # inicio/fin/duración de cada etapa + commit + host
```

Con SLURM:

```bash
tail -f logs/slurm_<jobid>.out
```

### 7. Empaquetar los resultados

`all`/`baselines` ya lo hacen automáticamente al final. Para empaquetar manual
(o re-empaquetar):

```bash
bash scripts/server/pack_results.sh            # incluye mlruns/
bash scripts/server/pack_results.sh --no-mlruns  # omite mlruns/ (puede ser grande)
# o: make server-pack
```

Genera `server_results_<host>_<timestamp>.tar.gz` con `results/`, `logs/`,
`models/` (boosters de LightGBM) y opcionalmente `mlruns/`. Archivos
faltantes se omiten con advertencia, no rompen el empaquetado.

### 8. Traer el tarball a la máquina local

`pack_results.sh` imprime el comando `scp` exacto al terminar. En general,
desde la máquina LOCAL:

```bash
scp usuario@servidor:~/mad_disertacion/server_results_<host>_<timestamp>.tar.gz .
```

### 9. Importar en el repo local

```bash
make import-results TARBALL=server_results_<host>_<timestamp>.tar.gz
```

Extrae el tarball (`results/`, `models/`, `logs/`, `mlruns/`), corre
`python -m src.models.run_baselines --check-only` para verificar integridad,
y muestra los próximos pasos de `git add`.

### 10. Commitear

Solo estos tres artefactos de S3 son commiteables por defecto (excepciones ya
declaradas en `.gitignore`):

```bash
git add results/baseline_results.csv results/baseline_metrics.json results/shap_baseline_lgbm.csv
git commit -m "feat(S3): incorporar resultados baseline del servidor universitario"
```

`logs/` y `server_results_*.tar.gz` están en `.gitignore` y nunca se commitean.

## Duraciones esperadas (M5 completo)

| Etapa | Duración estimada |
|---|---|
| `data` (descarga M5 + FRED, primera vez) | ~1 min de cómputo + tiempo de descarga (varía con la red) |
| `features` (feature engineering S2) | minutos |
| SeasonalNaive (dentro de `baselines`) | ~0,65 h en 16 cores |
| 5 runs LightGBM (dentro de `baselines`: A/B/C tweedie + A/B regression) | ~5-10 min por run |
| `shap-analysis` (reentrena LightGBM B + SHAP) | ~10-20 min |
| Etapa `baselines` completa (`baselines-all`) | ~1-1,5 h |

(AutoARIMA y el resto de modelos estadísticos fueron removidos del alcance;
sin ellos el tiempo estadístico baja de ~18,8 h a bien menos de 1 h.)

## Troubleshooting

**OOM en la Config B de LightGBM** — el pico extrapolado sobre el M5 completo
es ~50-52 GB. Si el proceso muere por falta de memoria: correr en un nodo con
más RAM, o reducir los orígenes de validación de 13 a 4 (trimestrales), lo
que divide el costo por ~3,25 sin invalidar H₁ (el bootstrap pareado
remuestrea series, no ventanas). Esa palanca existe en `src/models/splits.py`
(`validation_windows`) — no se implementa aquí, solo se deja constancia.

**`nvidia-smi` no encontrado / GPU no detectada** — normal para S1-S3 (no
necesitan GPU). Solo importa para S4 (TFT), aún no implementado.

**`.env` incompleto** — `setup_env.sh` avisa si faltan `FRED_API_KEY`,
`KAGGLE_USERNAME` o `KAGGLE_KEY`. Copiar el `.env` real desde local (paso 2).

**El servidor no tiene SLURM** — usar `tmux` o `nohup` con `run_pipeline.sh`
directamente (opciones A/B del paso 5). `slurm_job.sbatch` es opcional.

**El proceso se interrumpió a mitad de camino** — volver a ejecutar
`run_pipeline.sh` con la misma etapa: los targets de make son idempotentes
(verifican artefactos existentes antes de recomputar), así que el run se
retoma sin rehacer lo ya completado.

**RAM por debajo de 64 GB** — `setup_env.sh` lo detecta con `free -g` y lo
advierte. Pedir un nodo distinto o aplicar la palanca de validación de arriba.
