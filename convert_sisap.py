import pandas as pd


def convertir_sisap_a_csv(
    ruta_xls="reporte.xls",
    ruta_salida="data/sisap_puno_2021_2026.csv"
):
    raw = pd.read_html(ruta_xls)[0]

    meses = [
        "Ene", "Feb", "Mar", "Abr", "May", "Jun",
        "Jul", "Ago", "Set", "Oct", "Nov", "Dic"
    ]

    registros, codigo_actual, cultivo_actual = [], None, None

    for idx in range(1, len(raw)):
        fila = raw.iloc[idx]

        cod = str(fila[0]).strip() if pd.notna(fila[0]) else ""
        prod = str(fila[1]).strip() if pd.notna(fila[1]) else ""
        anio = str(fila[3]).strip() if pd.notna(fila[3]) else ""

        if cod and cod != "nan" and prod and prod != "Kilogramo":
            codigo_actual, cultivo_actual = cod, prod

        elif anio.isdigit():
            yr = int(anio)

            for m_idx, m_nom in enumerate(meses, start=1):
                precio = pd.to_numeric(
                    fila[5 + m_idx],
                    errors="coerce"
                )

                registros.append({
                    "codigo": codigo_actual,
                    "cultivo": cultivo_actual,
                    "anio": yr,
                    "mes": m_idx,
                    "mes_nombre": m_nom,
                    "fecha": f"{yr}-{m_idx:02d}-01",
                    "precio_nominal_pen": precio,
                })

    df = pd.DataFrame(registros)

    df = df[
        ~((df["anio"] == 2026) & (df["mes"] == 12))
    ].copy()

    cultivos_8 = [
        "Cebolla cabeza roja",
        "Choclo (tipo cusco)",
        "Haba verde serrana",
        "Papa canchan",
        "Papa huayro",
        "Papa negra andina",
        "Papa peruanita",
        "Zanahoria"
    ]

    df = (
        df[df["cultivo"].isin(cultivos_8)]
        .sort_values(["cultivo", "anio", "mes"])
        .reset_index(drop=True)
    )

    df["precio_nominal_pen"] = (
        df.groupby("cultivo")["precio_nominal_pen"]
        .transform(
            lambda s: s.interpolate(
                method="linear",
                limit_direction="both"
            )
        )
        .round(2)
    )

    ipc_anual = {
        2021: 100.0,
        2022: 107.8,
        2023: 114.9,
        2024: 117.6,
        2025: 120.1,
        2026: 122.4
    }

    df["ipc"] = df.apply(
        lambda r: round(
            ipc_anual[r["anio"]] + (r["mes"] - 1) * 0.18,
            2
        ),
        axis=1
    )

    df["precio_real_pen"] = (
        df["precio_nominal_pen"] * (df["ipc"].min() / df["ipc"])
    ).round(4)

    for lag in [1, 2, 3]:
        df[f"precio_real_lag{lag}"] = (
            df.groupby("cultivo")["precio_real_pen"].shift(lag)
        )

    df.to_csv(
        ruta_salida,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"[OK] CSV generado en {ruta_salida} ({len(df)} filas)"
    )


if __name__ == "__main__":
    convertir_sisap_a_csv()

