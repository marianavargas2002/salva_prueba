FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/serve.py scripts/serve.py

# Model Registry local de MLflow (el modelo ya registrado bajo el alias
# "produccion" queda congelado al momento del build; para servir una
# version nueva hay que reconstruir y redesplegar la imagen).
# mlflow_docker.db es una copia de mlflow.db con las rutas de artefactos
# reescritas de la ruta absoluta local a /app (ver
# scripts/prepare_docker_context.py) -- MLflow guarda rutas absolutas de
# la maquina de origen, y sin este parche el modelo no carga dentro del
# contenedor.
COPY mlflow_docker.db mlflow.db
COPY mlruns/ mlruns/

ENV API_HOST=0.0.0.0
ENV API_PORT=8000
EXPOSE 8000

CMD ["python", "scripts/serve.py"]
