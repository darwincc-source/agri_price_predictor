
import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "agripredicts_puno.db"

app = FastAPI(
    title="AgriPredicts Puno",
    version="2.1.0"
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)

ARTIFACT = joblib.load(
    BASE_DIR / "models" / "agripredicts_rf_pooled.joblib"
)

MODEL, FEATURE_COLS = (
    ARTIFACT["model"],
    ARTIFACT["feature_columns"]
)

PROVINCIAS = {
    p["provincia"]: p
    for p in ARTIFACT["provincias"]
}

METRICS = json.load(
    open(
        BASE_DIR / "models" / "metrics.json",
        "r",
        encoding="utf-8"
    )
)


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


class PrediccionRequest(BaseModel):
    cultivo: str
    provincia: str
    mes: int
    anio: int = 2026
    tmin_mes: float | None = None
    lluvia_lag6_mm: float | None = None


@app.get("/", response_class=HTMLResponse)
async def home():
    return FileResponse(
        BASE_DIR / "templates" / "index.html"
    )


@app.get("/api/metadata")
async def get_metadata():
    with get_db_connection() as conn:
        cultivos = [
            r["nombre"]
            for r in conn.execute(
                "SELECT nombre FROM cultivos ORDER BY nombre"
            ).fetchall()
        ]

        provincias = [
            dict(r)
            for r in conn.execute("""
                SELECT nombre AS provincia, capital, lat, lon, altitud_msnm,
                       tiempo_hub_min, densidad_pob, bio6_tmin, bio12_pp
                FROM provincias
            """).fetchall()
        ]

    return {
        "cultivos": cultivos,
        "provincias": provincias,
        "metrics": METRICS
    }


@app.get("/api/historico")
async def get_historico(cultivo: str, provincia: str = "Puno"):

    query = """
        SELECT mes_nombre, anio, precio_puno_nominal, precio_local_nominal,
               precio_local_real, tmin_mes, lluvia_lag6_mm
        FROM panel_espaciotemporal
        WHERE cultivo = ? AND provincia = ?
        ORDER BY anio ASC, mes ASC
    """

    with get_db_connection() as conn:
        rows = conn.execute(
            query,
            (cultivo, provincia)
        ).fetchall()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="Cultivo o provincia no encontrados en SQLite"
        )

    return {
        "meses_etiqueta": [
            f"{r['mes_nombre']}-{str(r['anio'])[2:]}"
            for r in rows
        ],
        "precio_puno_nominal": [
            r["precio_puno_nominal"]
            for r in rows
        ],
        "precio_local_nominal": [
            r["precio_local_nominal"]
            for r in rows
        ],
        "precio_local_real": [
            r["precio_local_real"]
            for r in rows
        ],
        "tmin_mes": [
            r["tmin_mes"]
            for r in rows
        ],
        "lluvia_lag6_mm": [
            r["lluvia_lag6_mm"]
            for r in rows
        ],
    }


@app.get("/api/mapa")
async def get_mapa(cultivo: str, anio: int = 2026, mes: int = 11):

    query = """
        SELECT provincia, capital, lat, lon, altitud_msnm, tiempo_hub_min,
               precio_local_nominal, precio_puno_nominal
        FROM panel_espaciotemporal
        WHERE cultivo = ? AND anio = ? AND mes = ?
    """

    with get_db_connection() as conn:
        rows = conn.execute(
            query,
            (cultivo, anio, mes)
        ).fetchall()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="Sin registros espaciales para ese periodo"
        )

    precio_ref = float(rows[0]["precio_puno_nominal"])

    return {
        "provincias": [
            {
                "provincia": r["provincia"],
                "capital": r["capital"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "altitud_msnm": int(r["altitud_msnm"]),
                "tiempo_hub_min": int(r["tiempo_hub_min"]),
                "precio_local_nominal": float(r["precio_local_nominal"]),
                "precio_puno_nominal": precio_ref,
                "brecha_vs_hub": round(
                    precio_ref - float(r["precio_local_nominal"]),
                    2
                ),
            }
            for r in rows
        ]
    }


@app.post("/api/predecir")
async def predecir(req: PrediccionRequest):

    if req.provincia not in PROVINCIAS:
        raise HTTPException(
            status_code=400,
            detail="Provincia no soportada"
        )

    prov = PROVINCIAS[req.provincia]


    query_lags = """
        SELECT precio_local_nominal, tmin_mes, lluvia_lag6_mm
        FROM panel_espaciotemporal
        WHERE cultivo = ? AND provincia = ?
        ORDER BY anio DESC, mes DESC
        LIMIT 3
    """

    with get_db_connection() as conn:
        ultimos = conn.execute(
            query_lags,
            (req.cultivo, req.provincia)
        ).fetchall()

    if len(ultimos) < 3:
        raise HTTPException(
            status_code=404,
            detail="Historial insuficiente para rezagos autorregresivos"
        )


    cpi_act, cpi_base = 124.2, ARTIFACT["cpi_base"]

    l1_n = float(ultimos[0]["precio_local_nominal"])
    l2_n = float(ultimos[1]["precio_local_nominal"])
    l3_n = float(ultimos[2]["precio_local_nominal"])

    l1_r, l2_r, l3_r = (
        l1_n * (cpi_base / cpi_act),
        l2_n * (cpi_base / cpi_act),
        l3_n * (cpi_base / cpi_act)
    )


    row = {
        c: 0.0
        for c in FEATURE_COLS
    }

    row.update({
        "mes": float(req.mes),
        "anio": float(req.anio),
        "ipc": float(cpi_act),
        "tiempo_hub_min": float(prov["tiempo_hub_min"]),
        "altitud_msnm": float(prov["altitud_msnm"]),
        "densidad_pob": float(prov["densidad_pob"]),
        "bio6_tmin": float(prov["bio6_tmin"]),
        "bio12_pp": float(prov["bio12_pp"]),
        "tmin_mes": float(
            req.tmin_mes
            if req.tmin_mes is not None
            else ultimos[0]["tmin_mes"]
        ),
        "lluvia_lag6_mm": float(
            req.lluvia_lag6_mm
            if req.lluvia_lag6_mm is not None
            else ultimos[0]["lluvia_lag6_mm"]
        ),
        "lag1_real": l1_r,
        "lag2_real": l2_r,
        "lag3_real": l3_r,
        f"cultivo_{req.cultivo}": 1.0,
    })

    X_in = pd.DataFrame([row])[FEATURE_COLS]


    preds = np.array([
        t.predict(X_in.values)[0]
        for t in MODEL.estimators_
    ])

    pred_real, f_nom = (
        float(np.mean(preds)),
        cpi_act / cpi_base
    )

    pred_nom = round(pred_real * f_nom, 2)

    ic_inf = round(
        float(np.percentile(preds, 10)) * f_nom,
        2
    )

    ic_sup = round(
        float(np.percentile(preds, 90)) * f_nom,
        2
    )


    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO historial_predicciones (
                cultivo, provincia, anio_objetivo, mes_objetivo,
                precio_predicho_nominal, ic_inferior, ic_superior
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            req.cultivo,
            req.provincia,
            req.anio,
            req.mes,
            pred_nom,
            ic_inf,
            ic_sup
        ))

        conn.commit()


    meses_n = [
        "Ene", "Feb", "Mar", "Abr", "May", "Jun",
        "Jul", "Ago", "Set", "Oct", "Nov", "Dic"
    ]

    tray, a1, a2, a3, mc, yc = (
        [],
        l1_r,
        l2_r,
        l3_r,
        req.mes,
        req.anio
    )

    for _ in range(6):
        Xs = X_in.copy()

        Xs["mes"], Xs["anio"], Xs["lag1_real"], Xs["lag2_real"], Xs["lag3_real"] = (
            float(mc),
            float(yc),
            a1,
            a2,
            a3
        )

        pr = float(MODEL.predict(Xs)[0])

        tray.append({
            "etiqueta": f"{meses_n[mc - 1]} {yc}",
            "precio_nominal": round(pr * f_nom, 2)
        })

        a3, a2, a1 = a2, a1, pr

        mc = 1 if mc == 12 else mc + 1
        yc = yc + 1 if mc == 1 else yc


    return {
        "cultivo": req.cultivo,
        "provincia": req.provincia,
        "precio_predicho_nominal": pred_nom,
        "precio_predicho_real": round(pred_real, 3),
        "ic_90_nominal": [ic_inf, ic_sup],
        "variacion_vs_lag1_pct": round(
            ((pred_nom - l1_n) / l1_n) * 100,
            2
        ),
        "lags_usados_nominal": [
            round(l1_n, 2),
            round(l2_n, 2),
            round(l3_n, 2)
        ],
        "proyeccion_3m": tray,
    }



@app.get("/api/historial-predicciones")
async def get_historial_predicciones(limit: int = 20):

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT id, fecha_consulta, cultivo, provincia, anio_objetivo,
                   mes_objetivo, precio_predicho_nominal, ic_inferior, ic_superior
            FROM historial_predicciones
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return {
        "registros": [
            dict(r)
            for r in rows
        ]
    }
