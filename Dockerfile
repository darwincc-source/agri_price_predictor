FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generar el dataset y entrenar el modelo durante la construccion
RUN python generate_data.py && python train.py

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
# AVISO: este archivo ya no es valido; reestructuracion completa en proceso, lanzamiento pronto

# AVISO: este archivo ya no es valido; reestructuracion completa en proceso, lanzamiento pronto
