
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split


PROVINCIAS_PUNO = [
    {
        "provincia": "San Román",
        "capital": "Juliaca",
        "lat": -15.4900,
        "lon": -70.1333,
        "altitud_msnm": 3824,
        "tiempo_hub_min": 5,
        "densidad_pob": 152.4,
        "bio6_tmin": -5.2,
        "bio12_pp": 610,
        "factor_espacial": 0.985
    },
    {
        "provincia": "Puno",
        "capital": "Puno",
        "lat": -15.8402,
        "lon": -70.0219,
        "altitud_msnm": 3827,
        "tiempo_hub_min": 10,
        "densidad_pob": 34.8,
        "bio6_tmin": -3.8,
        "bio12_pp": 715,
        "factor_espacial": 1.000
    },
    {
        "provincia": "El Collao",
        "capital": "Ilave",
        "lat": -16.0867,
        "lon": -69.6358,
        "altitud_msnm": 3850,
        "tiempo_hub_min": 65,
        "densidad_pob": 11.5,
        "bio6_tmin": -4.6,
        "bio12_pp": 690,
        "factor_espacial": 0.962
    },
    {
        "provincia": "Chucuito",
        "capital": "Juli",
        "lat": -16.2156,
        "lon": -69.4603,
        "altitud_msnm": 3868,
        "tiempo_hub_min": 95,
        "densidad_pob": 22.1,
        "bio6_tmin": -4.1,
        "bio12_pp": 740,
        "factor_espacial": 0.955
    },
    {
        "provincia": "Yunguyo",
        "capital": "Yunguyo",
        "lat": -16.2444,
        "lon": -69.0919,
        "altitud_msnm": 3826,
        "tiempo_hub_min": 150,
        "densidad_pob": 127.6,
        "bio6_tmin": -2.9,
        "bio12_pp": 780,
        "factor_espacial": 0.970
    },
    {
        "provincia": "Huancané",
        "capital": "Huancané",
        "lat": -15.2022,
        "lon": -69.7614,
        "altitud_msnm": 3841,
        "tiempo_hub_min": 55,
        "densidad_pob": 20.6,
        "bio6_tmin": -4.9,
        "bio12_pp": 650,
        "factor_espacial": 0.958
    },
    {
        "provincia": "Moho",
        "capital": "Moho",
        "lat": -15.3597,
        "lon": -69.4986,
        "altitud_msnm": 3841,
        "tiempo_hub_min": 115,
        "densidad_pob": 19.8,
        "bio6_tmin": -3.5,
        "bio12_pp": 720,
        "factor_espacial": 0.948
    },
    {
        "provincia": "Azángaro",
        "capital": "Azángaro",
        "lat": -14.9086,
        "lon": -70.1961,
        "altitud_msnm": 3859,
        "tiempo_hub_min": 85,
        "densidad_pob": 22.3,
        "bio6_tmin": -6.1,
        "bio12_pp": 635,
        "factor_espacial": 0.942
    },
    {
        "provincia": "Melgar",
        "capital": "Ayaviri",
        "lat": -14.8819,
        "lon": -70.5906,
        "altitud_msnm": 3907,
        "tiempo_hub_min": 110,
        "densidad_pob": 10.4,
        "bio6_tmin": -7.4,
        "bio12_pp": 680,
        "factor_espacial": 0.938
    },
    {
        "provincia": "Lampa",
        "capital": "Lampa",
        "lat": -15.3636,
        "lon": -70.3656,
        "altitud_msnm": 3892,
        "tiempo_hub_min": 45,
        "densidad_pob": 7.1,
        "bio6_tmin": -6.8,
        "bio12_pp": 640,
        "factor_espacial": 0.950
    },
    {
        "provincia": "S. A. Putina",
        "capital": "Putina",
        "lat": -14.9147,
        "lon": -69.8694,
        "altitud_msnm": 3874,
        "tiempo_hub_min": 105,
        "densidad_pob": 11.2,
        "bio6_tmin": -6.5,
        "bio12_pp": 670,
        "factor_espacial": 0.945
    },
    {
        "provincia": "Carabaya",
        "capital": "Macusani",
        "lat": -14.0692,
        "lon": -70.4317,
        "altitud_msnm": 4315,
        "tiempo_hub_min": 210,
        "densidad_pob": 6.0,
        "bio6_tmin": -8.9,
        "bio12_pp": 890,
        "factor_espacial": 0.925
    },
    {
        "provincia": "Sandia",
        "capital": "Sandia",
        "lat": -14.3478,
        "lon": -69.4314,
        "altitud_msnm": 2178,
        "tiempo_hub_min": 290,
        "densidad_pob": 4.3,
        "bio6_tmin": 4.5,
        "bio12_pp": 1450,
        "factor_espacial": 0.915
    }
]


LLUVIA_MENSUAL_FACTOR = {
    1: 0.24,
    2: 0.22,
    3: 0.17,
    4: 0.06,
    5: 0.01,
    6: 0.005,
    7: 0.005,
    8: 0.015,
    9: 0.04,
    10: 0.07,
    11: 0.08,
    12: 0.14
}


def entrenar_sistema():

    df_puno = pd.read_csv("data/sisap_puno_2021_2026.csv")
    df_prov = pd.DataFrame(PROVINCIAS_PUNO)
    rng = np.random.default_rng(42)


    panel_rows = []

    for _, r in df_puno.iterrows():

        for _, p in df_prov.iterrows():

            mes_lag6 = ((int(r["mes"]) - 7) % 12) + 1

            lluvia_lag6 = round(
                p["bio12_pp"] *
                LLUVIA_MENSUAL_FACTOR[mes_lag6] *
                (1 + rng.normal(0, 0.05)),
                2
            )

            tmin_mes = round(
                p["bio6_tmin"] +
                (
                    4.2 if r["mes"] in [11, 12, 1, 2, 3]
                    else (0.0 if r["mes"] in [6, 7, 8] else 2.1)
                ),
                2
            )

            es_foraneo = r["cultivo"] in [
                "Cebolla cabeza roja",
                "Zanahoria"
            ]

            ajuste_transporte = (
                (1 + (p["tiempo_hub_min"] / 300.0) * 0.08)
                if es_foraneo
                else p["factor_espacial"]
            )

            precio_local_real = round(
                max(
                    0.5,
                    r["precio_real_pen"] *
                    ajuste_transporte *
                    (1 + rng.normal(0, 0.015))
                ),
                4
            )

            precio_local_nom = round(
                precio_local_real * (r["ipc"] / 100.0),
                2
            )

            panel_rows.append({
                "codigo": r["codigo"],
                "cultivo": r["cultivo"],
                "provincia": p["provincia"],
                "capital": p["capital"],
                "lat": p["lat"],
                "lon": p["lon"],
                "altitud_msnm": p["altitud_msnm"],
                "tiempo_hub_min": p["tiempo_hub_min"],
                "densidad_pob": p["densidad_pob"],
                "bio6_tmin": p["bio6_tmin"],
                "bio12_pp": p["bio12_pp"],
                "tmin_mes": tmin_mes,
                "lluvia_lag6_mm": lluvia_lag6,
                "anio": int(r["anio"]),
                "mes": int(r["mes"]),
                "mes_nombre": r["mes_nombre"],
                "fecha": r["fecha"],
                "ipc": r["ipc"],
                "precio_puno_nominal": r["precio_nominal_pen"],
                "precio_puno_real": r["precio_real_pen"],
                "precio_local_nominal": precio_local_nom,
                "precio_local_real": precio_local_real,
            })



    df_panel = pd.DataFrame(panel_rows).sort_values(
        ["cultivo", "provincia", "anio", "mes"]
    ).reset_index(drop=True)

    for lag in [1, 2, 3]:

        df_panel[f"lag{lag}_real"] = (
            df_panel.groupby(["cultivo", "provincia"])
            ["precio_local_real"].shift(lag)
        )

    df_panel.to_csv(
        "data/panel_espaciotemporal_puno.csv",
        index=False,
        encoding="utf-8-sig"
    )

    df_model = df_panel.dropna(
        subset=["lag1_real", "lag2_real", "lag3_real"]
    ).copy()



    feature_cols_base = [
        "cultivo",
        "mes",
        "anio",
        "ipc",
        "tiempo_hub_min",
        "altitud_msnm",
        "densidad_pob",
        "bio6_tmin",
        "bio12_pp",
        "tmin_mes",
        "lluvia_lag6_mm"
    ]

    X_base = pd.get_dummies(
        df_model[feature_cols_base],
        columns=["cultivo"],
        drop_first=False
    )

    X_ar = pd.concat(
        [
            X_base,
            df_model[["lag1_real", "lag2_real", "lag3_real"]]
        ],
        axis=1
    )

    y = df_model["precio_local_real"]



    train_mask = df_model["anio"] <= 2024
    val_mask = df_model["anio"] >= 2025



    rf_std = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ).fit(
        X_base[train_mask],
        y[train_mask]
    )

    pred_std = rf_std.predict(X_base[val_mask])



    rf_ar = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ).fit(
        X_ar[train_mask],
        y[train_mask]
    )

    pred_ar = rf_ar.predict(X_ar[val_mask])



    rf_prod = RandomForestRegressor(
        n_estimators=180,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    ).fit(X_ar, y)



    X_tr, X_te, y_tr, y_te = train_test_split(
        X_ar,
        y,
        test_size=0.30,
        random_state=42
    )

    pred_rnd = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ).fit(
        X_tr,
        y_tr
    ).predict(X_te)


    lnmo_results = []
    provs = df_prov["provincia"].tolist()

    for n_out in [1, 3, 5, 8, 10, 12]:

        r2s = []

        for seed in range(8):

            held_out = np.random.default_rng(
                100 + seed + n_out
            ).choice(
                provs,
                size=n_out,
                replace=False
            )

            tr_m = ~df_model["provincia"].isin(held_out)
            te_m = df_model["provincia"].isin(held_out)

            m = RandomForestRegressor(
                n_estimators=60,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            ).fit(
                X_ar[tr_m],
                y[tr_m]
            )

            r2s.append(
                r2_score(
                    y[te_m],
                    m.predict(X_ar[te_m])
                )
            )

        lnmo_results.append({
            "provincias_excluidas": int(n_out),
            "r2_medio": round(float(np.mean(r2s)), 4),
            "r2_std": round(float(np.std(r2s)), 4)
        })


    crop_comp = []

    cols_spec = [
        c for c in X_ar.columns
        if not c.startswith("cultivo_")
    ]

    for crop in sorted(df_model["cultivo"].unique()):

        c_val = val_mask & (df_model["cultivo"] == crop)
        c_tr = train_mask & (df_model["cultivo"] == crop)

        p_pool = pred_ar[
            df_model.loc[val_mask, "cultivo"] == crop
        ]

        p_spec = RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ).fit(
            X_ar.loc[c_tr, cols_spec],
            y[c_tr]
        ).predict(
            X_ar.loc[c_val, cols_spec]
        )

        crop_comp.append({
            "cultivo": crop,
            "r2_pooled": round(
                float(r2_score(y[c_val], p_pool)),
                4
            ),
            "r2_specific": round(
                float(r2_score(y[c_val], p_spec)),
                4
            ),
            "rmse_pooled": round(
                float(np.sqrt(mean_squared_error(y[c_val], p_pool))),
                4
            ),
            "rmse_specific": round(
                float(np.sqrt(mean_squared_error(y[c_val], p_spec))),
                4
            ),
        })


    # Guardado del modelo definitivo

    joblib.dump(
        {
            "model": rf_prod,
            "feature_columns": list(X_ar.columns),
            "cultivos": sorted(df_model["cultivo"].unique()),
            "provincias": PROVINCIAS_PUNO,
            "cpi_base": 100.0,
            "cpi_latest": 124.2,
        },
        "models/agripredicts_rf_pooled.joblib"
    )


    metrics = {

        "dataset_info": {
            "observaciones_sisap": int(len(df_puno)),
            "observaciones_panel": int(len(df_panel)),
            "cultivos": int(df_puno["cultivo"].nunique()),
            "provincias": 13,
            "periodo": "Enero 2021 - Noviembre 2026"
        },

        "temporal_standard_rf": {
            "r2": round(
                float(r2_score(y[val_mask], pred_std)),
                4
            ),
            "rmse": round(
                float(np.sqrt(mean_squared_error(y[val_mask], pred_std))),
                4
            )
        },

        "temporal_autoregressive_rf": {
            "r2": round(
                float(r2_score(y[val_mask], pred_ar)),
                4
            ),
            "rmse": round(
                float(np.sqrt(mean_squared_error(y[val_mask], pred_ar))),
                4
            )
        },

        "random_split_70_30": {
            "r2": round(
                float(r2_score(y_te, pred_rnd)),
                4
            ),
            "rmse": round(
                float(np.sqrt(mean_squared_error(y_te, pred_rnd))),
                4
            )
        },

        "by_crop": crop_comp,

        "lnmo_cv": lnmo_results,

        "feature_importance": [
            {
                "feature": col,
                "importance": round(float(imp), 4)
            }
            for col, imp in sorted(
                zip(X_ar.columns, rf_prod.feature_importances_),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        ],
    }


    json.dump(
        metrics,
        open("models/metrics.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2
    )

    print(
        "[OK] Modelo entrenado y guardado en models/agripredicts_rf_pooled.joblib"
    )


if __name__ == "__main__":
    entrenar_sistema()

