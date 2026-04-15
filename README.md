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
Ejercicio_uno/
|-- main.py                  # Ejecuta el pipeline una sola vez
|-- deploy.py                # Crea deployment programado en Prefect
|-- src/
|   |-- config.py            # Configuracion central del proyecto
|   |-- data.py              # Descarga, validacion y split temporal
|   |-- features.py          # Feature engineering con DictVectorizer
|   |-- modeling.py          # Optuna + XGBoost + MLflow
|   `-- pipeline.py          # Flow principal de Prefect
|-- .env.example             # Variables de entorno del proyecto
`-- pyproject.toml           # Dependencias con uv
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

## Instalacion

```bash
uv sync
```

Opcional (usar archivo de entorno):

```bash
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

```bash
uv run mlflow ui
```

Luego abrir:

`http://127.0.0.1:5000`

## Notas de evaluacion academica

- Se uso una sola fuente mensual y split 80/20 para que el experimento sea reproducible.
- El pipeline esta modularizado para evaluar cada etapa por separado.
- Los artifacts principales (modelo y `DictVectorizer`) se guardan localmente y en MLflow.

## Subir a GitHub

Sugerencia de nombre de repositorio:

- `nyc-taxi-mlops-academic`
- alternativa en espanol: `mlops-ejercicio1-nyc-taxi`

No es obligatorio renombrar la carpeta local `Ejercicio_uno` para subir a GitHub.  
Puedes mantener el nombre local y crear el repositorio remoto con el nombre que prefieras.

