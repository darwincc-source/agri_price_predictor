import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "agripredicts_puno.db"


def construir_base_datos():
    df_sisap = pd.read_csv(BASE_DIR / "data" / "sisap_puno_2021_2026.csv")
    df_panel = pd.read_csv(BASE_DIR / "data" / "panel_espaciotemporal_puno.csv")

    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS cultivos (
                cultivo_id INTEGER PRIMARY KEY AUTOINCREMENT,
                codigo TEXT UNIQUE NOT NULL,
                nombre TEXT UNIQUE NOT NULL
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS provincias (
                provincia_id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT UNIQUE NOT NULL,
                capital TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                altitud_msnm INTEGER NOT NULL,
                tiempo_hub_min INTEGER NOT NULL,
                densidad_pob REAL NOT NULL,
                bio6_tmin REAL NOT NULL,
                bio12_pp REAL NOT NULL
            );
        """)

        df_sisap.to_sql("precios_sisap", conn, if_exists="replace", index=False)

        df_panel.to_sql("panel_espaciotemporal", conn, if_exists="replace", index=False)

        cur.execute("DELETE FROM cultivos;")
        cultivos_unicos = df_sisap[["codigo", "cultivo"]].drop_duplicates().values.tolist()
        cur.executemany("INSERT INTO cultivos (codigo, nombre) VALUES (?, ?);", cultivos_unicos)

        cur.execute("DELETE FROM provincias;")
        prov_cols = [
            "provincia", "capital", "lat", "lon", "altitud_msnm",
            "tiempo_hub_min", "densidad_pob", "bio6_tmin", "bio12_pp"
        ]
        provs_unicas = df_panel[prov_cols].drop_duplicates().values.tolist()
        cur.executemany("""
            INSERT INTO provincias (
                nombre, capital, lat, lon, altitud_msnm,
                tiempo_hub_min, densidad_pob, bio6_tmin, bio12_pp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, provs_unicas)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS historial_predicciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha_consulta TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                cultivo TEXT NOT NULL,
                provincia TEXT NOT NULL,
                anio_objetivo INTEGER NOT NULL,
                mes_objetivo INTEGER NOT NULL,
                precio_predicho_nominal REAL NOT NULL,
                ic_inferior REAL NOT NULL,
                ic_superior REAL NOT NULL
            );
        """)


        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_panel_cultivo_prov_fecha
            ON panel_espaciotemporal (cultivo, provincia, anio, mes);
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_panel_cultivo_fecha
            ON panel_espaciotemporal (cultivo, anio, mes);
        """)
        conn.commit()

    print(f"[OK] Base de datos SQLite creada en: {DB_PATH}")


if __name__ == "__main__":
    construir_base_datos()