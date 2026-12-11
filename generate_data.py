import numpy as np
import pandas as pd


def generate_puno_agricultural_dataset(num_samples: int = 1200) -> pd.DataFrame:
  np.random.seed(42)

  products = ["Papa Nativa Canchan", "Papa Nativa Imilla", "Quinua Blanca", "Cebada"]
  data = []

  for _ in range(num_samples):
    prod = np.random.choice(products)

    # Base price range according to product
    base_price = (
        2.5
        if "Papa" in prod
        else (5.5 if prod == "Quinua Blanca" else 1.8)
    )

    # X1: Oferta semanal estimada en toneladas
    x1_oferta = np.random.uniform(5.0, 50.0)

    # X2: Volumen de precipitaciones acumuladas en mm
    x2_precipitacion = np.random.uniform(0.0, 120.0)

    # X3: Temperatura mínima extrema en °C
    x3_temp_min = np.random.uniform(-10.0, 10.0)

    # X4: Variación del precio de combustible/flete en S/.
    x4_flete = np.random.uniform(0.0, 3.5)

    # X5: Precio rezagado de la semana previa Y_{t-1}
    x5_precio_anterior = base_price + np.random.uniform(-0.5, 0.5)

    # Target calculation Y (Precio en S/./kg) with realistic weather/macro factors
    y_precio = (
        0.75 * x5_precio_anterior
        - 0.02 * x1_oferta
        - 0.003 * x2_precipitacion
        - 0.04 * x3_temp_min
        + 0.15 * x4_flete
        + np.random.normal(0, 0.15)
    )

    # Ensure price limits
    y_precio = max(1.0, round(y_precio, 2))

    data.append({
        "producto": prod,
        "oferta_toneladas": round(x1_oferta, 2),
        "precipitacion_mm": round(x2_precipitacion, 2),
        "temp_min_c": round(x3_temp_min, 2),
        "variacion_flete_soles": round(x4_flete, 2),
        "precio_rezagado_soles": round(x5_precio_anterior, 2),
        "precio_soles_kg": y_precio,
    })

  df = pd.DataFrame(data)
  df.to_csv("dataset_puno.csv", index=False)
  print("Dataset 'dataset_puno.csv' generado exitosamente.")
  return df


if __name__ == "__main__":
  generate_puno_agricultural_dataset()
# AVISO: este archivo ya no es valido; reestructuracion completa en proceso, lanzamiento pronto

# AVISO: este archivo ya no es valido; reestructuracion completa en proceso, lanzamiento pronto
