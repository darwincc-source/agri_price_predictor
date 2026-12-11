import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split


def train_and_evaluate():
  # Cargar datos
  try:
    df = pd.read_csv("dataset_puno.csv")
  except FileNotFoundError:
    from generate_data import generate_puno_agricultural_dataset

    df = generate_puno_agricultural_dataset()

  # Definición de variables independientes (X) y dependiente (Y)
  X = df[
      [
          "oferta_toneladas",
          "precipitacion_mm",
          "temp_min_c",
          "variacion_flete_soles",
          "precio_rezagado_soles",
      ]
  ]
  y = df["precio_soles_kg"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  models = {
      "Regresion Lineal Multiple": LinearRegression(),
      "Random Forest Regressor": RandomForestRegressor(
          n_estimators=100, random_state=42
      ),
      "Gradient Boosting Regressor": GradientBoostingRegressor(
          n_estimators=100, random_state=42
      ),
  }

  best_model = None
  best_r2 = -float("inf")
  best_name = ""

  print("=== EVALUACION DE MODELOS (PUNO - ALTIPLANO) ===")
  kf = KFold(n_splits=5, shuffle=True, random_state=42)

  for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    cv_scores = cross_val_score(
        model, X, y, cv=kf, scoring="r2"
    )

    print(f"\nModelo: {name}")
    print(f"MSE: {mse:.4f}")
    print(f"R2: {r2:.4f}")
    print(f"R2 Validacion Cruzada (K=5): {np.mean(cv_scores):.4f}")

    if r2 > best_r2:
      best_r2 = r2
      best_model = model
      best_name = name

  print(
      f"\n--> El mejor modelo fue '{best_name}' con R2 de {best_r2:.4f}. Guardando..."
  )
  joblib.dump(best_model, "best_model.joblib")
  print("Modelo guardado en 'best_model.joblib'.")


if __name__ == "__main__":
  train_and_evaluate()
# AVISO: este archivo ya no es valido; reestructuracion completa en proceso, lanzamiento pronto

# AVISO: este archivo ya no es valido; reestructuracion completa en proceso, lanzamiento pronto
