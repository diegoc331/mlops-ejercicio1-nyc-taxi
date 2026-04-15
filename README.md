# Ejercicio 1 - MLOps Academico (MLflow + Prefect)

Proyecto academico para predecir la duracion de viajes de NYC Taxi usando el flujo solicitado:

1. Descargar datos
2. Validar datos
3. Crear features con `DictVectorizer` (`PULocationID`, `DOLocationID`, `trip_distance`)
4. Registrar experimento en MLflow
5. Entrenar modelo final
6. Optimizar hiperparametros con Optuna (registrando trials en MLflow)

Se implementa el **orden tecnico correcto**: MLflow inicia antes de entrenar para registrar optimizacion y entrenamiento final de forma trazable.

## Arquitectura

```text
mlops-ejercicio1-nyc-taxi/
|-- main.py                  # Entrypoint de ejecucion unica; se usa para pruebas, laboratorio y corridas manuales sin scheduler.
|-- deploy.py                # Entrypoint de orquestacion programada; publica el flow en Prefect con cron para automatizar reentrenamientos.
|-- src/                     # Codigo fuente de negocio separado de scripts; mejora mantenibilidad, imports limpios y pruebas.
|   |-- config.py            # Configuracion central (rutas, split, MLflow URI, trials); evita hardcode y facilita reproducibilidad.
|   |-- data.py              # Ingesta + validacion + split temporal; encapsula la preparacion de datos en tareas reutilizables.
|   |-- features.py          # Construccion de matrices con DictVectorizer; asegura el mismo preprocesamiento en train y validacion.
|   |-- modeling.py          # Optimizacion (Optuna) y entrenamiento final (XGBoost) con registro en MLflow de params, metricas y artifacts.
|   `-- pipeline.py          # Flow principal que conecta todo en orden tecnico correcto: datos -> features -> optimize -> train.
|-- .env.example             # Plantilla de variables de entorno; documenta configuracion local sin exponer secretos.
`-- pyproject.toml           # Manifiesto del proyecto para uv (dependencias, version y metadatos reproducibles).
```

## Por que se uso cada recurso

- `XGBoost`: buen baseline para datos tabulares y entrenamiento rapido para entorno academico.
- `DictVectorizer`: transforma variables categoricas y numericas de forma reproducible sin pipeline complejo.
- `MLflow`: centraliza parametros, metricas y artifacts para comparar corridas.
- `Optuna`: permite optimizacion automatica y clara de hiperparametros.
- `Prefect`: orquesta pasos del flujo, maneja retries y facilita despliegues programados.
- `split temporal 80/20`: evita leakage de tiempo y refleja un escenario mas real de produccion.

## Requisitos

- Python 3.11+
- `uv` instalado
- Conexion a internet para descargar `green_tripdata_2023-01.parquet`

## Instalacion (orden cronologico recomendado)

1. Asegurar que no quede activo un entorno de otro proyecto:

```powershell
deactivate
```

2. Entrar a la raiz del proyecto:

```powershell
cd D:\Diego\projects\mlops_udem\mlops-ejercicio1-nyc-taxi
```

3. Crear el entorno virtual local del proyecto:

```powershell
uv ve
4. Instalar dependencias desde `pyproject.toml` y `uv.lock`:

```powershell
uv sync
```

5. Activar el entorno virtual del proyecto:

```powershell
.\.venv\Scripts\Activate.ps1
```

6. Opcional: crear `.env` desde plantilla:

```powershell
copy .env.example .env
```

## Ejecucion (una sola corrida)

```bash
uv run python main.py --year 2023 --month 1 --train-ratio 0.8
```

Ejemplo 70/30:

```bash
uv run python main.py --year 2023 --month 1 --train-ratio 0.7
```

## Ejecucion programada (orquestacion)

```bash
uv run python deploy.py
```

Esto levanta un deployment de Prefect con cron definido por `PREFECT_CRON` (por defecto cada 6 horas).

## Ver resultados

Iniciar interfaz de MLflow:

Ejecutar en una terminal dedicada (Terminal A):

```powershell
uv run mlflow ui --workers 1
```

Luego abrir en el navegador:

`http://127.0.0.1:5000`

Si también quieres la interfaz de Prefect:

Ejecutar en otra terminal distinta (Terminal B):

```powershell
uv run prefect server start
```

Luego abrir:

`http://127.0.0.1:4200`

## Troubleshooting rapido

### Problemas comunes

- Si ves un error relacionado con `OSError: [WinError 10022]` al iniciar MLflow, asegúrate de usar el comando con `--workers 1` en Windows.
- Si ves `ERR_CONNECTION_REFUSED` en `127.0.0.1`, la UI no está levantada. Ejecuta `uv run mlflow ui --workers 1` para MLflow o `uv run prefect server start` para Prefect.
- Si aparece el warning `VIRTUAL_ENV ... does not match the project environment path .venv`, estás en un entorno virtual de otra carpeta. Haz `deactivate`, entra al proyecto actual y activa `.\.venv\Scripts\Activate.ps1`.
- La primera corrida puede tardar más por descarga de datos e importación inicial de dependencias.

## Notas de evaluacion academica

- Se uso una sola fuente mensual y split 80/20 para que el experimento sea reproducible.
- El pipeline esta modularizado para evaluar cada etapa por separado.
- Los artifacts principales (modelo y `DictVectorizer`) se guardan localmente y en MLflow.

## Subir a GitHub

Sugerencia de nombre de repositorio:

- `nyc-taxi-mlops-academic`
- alternativa en espanol: `mlops-ejercicio1-nyc-taxi`
