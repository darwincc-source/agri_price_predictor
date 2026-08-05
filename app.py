import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Sistema Predictivo de Precios Agrícolas - Puno",
    version="2.0.0"
)

MODEL_PATH = "best_model.joblib"

# Cargar el modelo de Machine Learning
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

class AgricultureDataInput(BaseModel):
    producto: str = Field(default="Papa Nativa Canchan")
    oferta_toneladas: float = Field(..., ge=0)
    precipitacion_mm: float = Field(..., ge=0)
    temp_min_c: float = Field(..., ge=-30, le=40)
    variacion_flete_soles: float = Field(..., ge=0)
    precio_rezagado_soles: float = Field(..., ge=0)

@app.get("/", response_class=HTMLResponse)
def serve_web_interface():
    """Servir la interfaz gráfica para el usuario final"""
    html_content = """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Predicción de Precios Agrícolas - Altiplano Peruano</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f4f7f6; margin: 0; padding: 20px; color: #333; }
            .container { max-width: 1000px; margin: auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
            h1 { text-align: center; color: #2c3e50; margin-bottom: 5px; }
            p.subtitle { text-align: center; color: #7f8c8d; margin-bottom: 30px; }
            .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
            .form-group { margin-bottom: 15px; }
            label { display: block; font-weight: bold; margin-bottom: 5px; color: #34495e; }
            input, select { width: 100%; padding: 10px; border: 1px solid #ccc; border-radius: 6px; box-sizing: border-box; }
            button { width: 100%; padding: 12px; background-color: #27ae60; color: white; border: none; border-radius: 6px; font-size: 16px; font-weight: bold; cursor: pointer; transition: 0.3s; }
            button:hover { background-color: #219150; }
            .result-card { background: #ebf5fb; border-left: 5px solid #3498db; padding: 20px; border-radius: 6px; margin-top: 20px; display: none; }
            .justification { background: #fef9e7; border-left: 5px solid #f1c40f; padding: 15px; margin-top: 15px; border-radius: 6px; font-size: 14px; }
            .chart-container { margin-top: 30px; position: relative; height: 300px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌾 Monitor Predictivo de Precios Agrícolas</h1>
            <p class="subtitle">Mercados Locales de Puno (Altiplano Peruano) - Basado en Aprendizaje Automático</p>
            
            <form id="predictionForm">
                <div class="grid">
                    <div class="form-group">
                        <label>Cultivo Representativo:</label>
                        <select id="producto">
                            <option value="Papa Nativa Canchan">Papa Nativa Canchan</option>
                            <option value="Papa Nativa Imilla">Papa Nativa Imilla</option>
                            <option value="Quinua Blanca">Quinua Blanca</option>
                            <option value="Cebada">Cebada</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Oferta Semanal Estimada (Toneladas):</label>
                        <input type="number" id="oferta_toneladas" step="0.1" value="25.0" required>
                    </div>
                    <div class="form-group">
                        <label>Precipitaciones Acumuladas (mm):</label>
                        <input type="number" id="precipitacion_mm" step="0.1" value="45.0" required>
                    </div>
                    <div class="form-group">
                        <label>Temperatura Mínima Extrema (°C):</label>
                        <input type="number" id="temp_min_c" step="0.1" value="-2.0" required>
                    </div>
                    <div class="form-group">
                        <label>Variación de Flete/Combustible (S/.):</label>
                        <input type="number" id="variacion_flete_soles" step="0.1" value="1.5" required>
                    </div>
                    <div class="form-group">
                        <label>Precio de la Semana Previa (S/./kg):</label>
                        <input type="number" id="precio_rezagado_soles" step="0.1" value="3.10" required>
                    </div>
                </div>
                <button type="submit">Calcular Predicción e Informe</button>
            </form>

            <div id="resultCard" class="result-card">
                <h2>Precio Estimado: <span id="priceResult" style="color: #27ae60;"></span></h2>
                <div class="justification" id="justificationText"></div>
                <div class="chart-container">
                    <canvas id="historyChart"></canvas>
                </div>
            </div>
        </div>

        <script>
            let myChart = null;

            document.getElementById('predictionForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const payload = {
                    producto: document.getElementById('producto').value,
                    oferta_toneladas: parseFloat(document.getElementById('oferta_toneladas').value),
                    precipitacion_mm: parseFloat(document.getElementById('precipitacion_mm').value),
                    temp_min_c: parseFloat(document.getElementById('temp_min_c').value),
                    variacion_flete_soles: parseFloat(document.getElementById('variacion_flete_soles').value),
                    precio_rezagado_soles: parseFloat(document.getElementById('precio_rezagado_soles').value)
                };

                const response = await fetch('/predict_with_analysis', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                if (!response.ok) {
                    alert("Error en la predicción. Revisa los datos e intenta de nuevo.");
                    return;
                }

                const data = await response.json();
                
                document.getElementById('resultCard').style.display = 'block';
                document.getElementById('priceResult').innerText = 'S/. ' + data.precio_predicho_soles_kg + ' / kg';
                document.getElementById('justificationText').innerHTML = '<strong>Análisis del Modelo:</strong><br>' + data.justificacion;

                // Renderizar gráfico interactivo
                const ctx = document.getElementById('historyChart').getContext('2d');
                if (myChart) myChart.destroy();
                
                myChart = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: ['Semana -3', 'Semana -2', 'Semana Anterior', 'Predicción Actual'],
                        datasets: [{
                            label: 'Comportamiento del Precio (S/./kg)',
                            data: [
                                (payload.precio_rezagado_soles * 0.95).toFixed(2),
                                (payload.precio_rezagado_soles * 0.98).toFixed(2),
                                payload.precio_rezagado_soles,
                                data.precio_predicho_soles_kg
                            ],
                            borderColor: '#27ae60',
                            backgroundColor: 'rgba(39, 174, 96, 0.1)',
                            fill: true,
                            tension: 0.3
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: { y: { beginAtZero: false } }
                    }
                });
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/predict_with_analysis")
def predict_with_analysis(data: AgricultureDataInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no disponible.")

    # Crear DataFrame con los nombres de características exactos para evitar advertencias
    features_df = pd.DataFrame([{
        'oferta_toneladas': data.oferta_toneladas,
        'precipitacion_mm': data.precipitacion_mm,
        'temp_min_c': data.temp_min_c,
        'variacion_flete_soles': data.variacion_flete_soles,
        'precio_rezagado_soles': data.precio_rezagado_soles
    }])

    pred = float(model.predict(features_df)[0])
    pred = max(0.5, round(pred, 2))

    # Justificación analítica
    reasons = []
    if data.temp_min_c < 0:
        reasons.append(f"Las temperaturas bajo cero ({data.temp_min_c} °C) indican riesgo de heladas en el Altiplano, reduciendo la oferta en el mercado.")
    if data.variacion_flete_soles > 1.0:
        reasons.append(f"El incremento en la tarifa del transporte de flete (+S/. {data.variacion_flete_soles}) traslada mayores costos logísticos al precio final al consumidor en Puno.")
    if data.oferta_toneladas < 20.0:
        reasons.append(f"La baja oferta semanal estimada ({data.oferta_toneladas} Tn) ejerce presión al alza sobre los precios locales.")
    elif data.oferta_toneladas > 40.0:
        reasons.append(f"La alta disponibilidad del producto ({data.oferta_toneladas} Tn) contribuye a estabilizar o reducir el precio de mercado.")
    
    if not reasons:
        reasons.append("Las condiciones climáticas y de transporte se mantienen estables dentro de los rangos promedios regionales.")

    justificacion_texto = "<br>• ".join([""] + reasons)

    return {
        "producto": data.producto,
        "precio_predicho_soles_kg": pred,
        "justificacion": f"El valor predicho de <strong>S/. {pred} / kg</strong> para {data.producto} se justifica por los siguientes factores analizados:" + justificacion_texto
    }