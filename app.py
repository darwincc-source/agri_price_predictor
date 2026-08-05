import os
from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from pydantic import BaseModel, Field

app = FastAPI(
    title="API de Prediccion de Precios Agricolas - Altiplano Peruano",
    version="1.0.0",
    description="Servicio de estimacion de precios de productos agricolas en Puno mediante Gradient Boosting.",
)

MODEL_PATH = "best_model.joblib"

# Carga del modelo en memoria
if os.path.exists(MODEL_PATH):
  model = joblib.load(MODEL_PATH)
else:
  model = None


class AgricultureDataInput(BaseModel):
  oferta_toneladas: float = Field(
      ..., ge=0, description="Oferta semanal estimada en toneladas (X1)"
  )
  precipitacion_mm: float = Field(
      ..., ge=0, description="Volumen de precipitaciones acumuladas en mm (X2)"
  )
  temp_min_c: float = Field(
      ...,
      ge=-30,
      le=40,
      description="Temperatura minima extrema en °C (X3)",
  )
  variacion_flete_soles: float = Field(
      ...,
      ge=0,
      description="Variacion del precio de combustible/flete en S/. (X4)",
  )
  precio_rezagado_soles: float = Field(
      ..., ge=0, description="Precio rezagado de la semana previa Y_{t-1} (X5)"
  )


@app.get("/")
def home():
  return {
      "status": "online",
      "region": "Puno, Peru",
      "model_loaded": model is not None,
  }


@app.post("/predict")
def predict_price(data: AgricultureDataInput):
  if model is None:
    raise HTTPException(
        status_code=500,
        detail="El modelo no se encuentra cargado. Ejecute train.py primero.",
    )

  features = np.array([[
      data.oferta_toneladas,
      data.precipitacion_mm,
      data.temp_min_c,
      data.variacion_flete_soles,
      data.precio_rezagado_soles,
  ]])

  prediction = model.predict(features)[0]

  return {
      "precio_predicho_soles_kg": round(float(prediction), 2),
      "unidad": "S/./kg",
      "moneda": "PEN",
  }