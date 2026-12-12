"""
prueba_06_validacion_referencias.py

Validación controlada del pipeline.

Crea:
- 8 registros normales,
- 8 con depresión ST,
- 8 con elevación ST,
- 4 técnicamente no evaluables.

Después compara la predicción del pipeline contra una tabla de referencia.
"""

from __future__ import annotations

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ_PROYECTO / "resultados"
DATOS_GENERADOS_DIR = RAIZ_PROYECTO / "datos_prueba_generados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
DATOS_GENERADOS_DIR.mkdir(parents=True, exist_ok=True)
import csv
import json
import shutil

import numpy as np
import wfdb

from codigo_03_segmento_st_v3 import ConfiguracionST
from codigo_04_pipeline_wfdb_v4_validacion import ejecutar_pipeline_con_calidad
from codigo_06_validacion import (
    calcular_metricas,
    graficar_matriz_confusion,
    guardar_metricas_json,
)


BASE = DATOS_GENERADOS_DIR / "base_validacion_06"
REFERENCIAS = RESULTADOS_DIR / "referencias_prueba_06.csv"
PREDICCIONES = RESULTADOS_DIR / "resultado_prueba_06_predicciones.csv"
METRICAS = RESULTADOS_DIR / "resultado_prueba_06_metricas.json"
MATRIZ = RESULTADOS_DIR / "resultado_prueba_06_matriz_confusion.png"


def crear_ecg_controlado(
    desviacion_st_mv: float,
    fs: int = 500,
    duracion_s: int = 12,
    fc_lpm: int = 60,
    ruido_mv: float = 0.002,
    semilla: int = 1,
    defecto: str | None = None,
) -> np.ndarray:
    """Genera un ECG sencillo con valor ST conocido."""
    rng = np.random.default_rng(semilla)
    n = fs * duracion_s

    if defecto == "linea_plana":
        return np.zeros(n)

    if defecto == "demasiado_corto":
        n = fs * 3
        duracion_s = 3

    senal = rng.normal(0.0, ruido_mv, n)

    periodo = 60.0 / fc_lpm
    tiempos_r = np.arange(1.0, duracion_s - 0.5, periodo)
    picos_r = np.asarray(np.round(tiempos_r * fs), dtype=int)

    for pico in picos_r:
        # Onda P.
        centro_p = pico - int(0.18 * fs)
        sigma_p = max(1, int(0.025 * fs))
        idx = np.arange(
            max(0, centro_p - 4 * sigma_p),
            min(n, centro_p + 4 * sigma_p),
        )
        senal[idx] += 0.10 * np.exp(
            -0.5 * ((idx - centro_p) / sigma_p) ** 2
        )

        # Onda Q.
        centro_q = pico - int(0.025 * fs)
        sigma_q = max(1, int(0.008 * fs))
        idx = np.arange(
            max(0, centro_q - 4 * sigma_q),
            min(n, centro_q + 4 * sigma_q),
        )
        senal[idx] -= 0.15 * np.exp(
            -0.5 * ((idx - centro_q) / sigma_q) ** 2
        )

        # Pico R.
        sigma_r = max(1, int(0.010 * fs))
        idx = np.arange(
            max(0, pico - 4 * sigma_r),
            min(n, pico + 4 * sigma_r),
        )
        senal[idx] += 1.00 * np.exp(
            -0.5 * ((idx - pico) / sigma_r) ** 2
        )

        # Onda S.
        centro_s = pico + int(0.028 * fs)
        sigma_s = max(1, int(0.010 * fs))
        idx = np.arange(
            max(0, centro_s - 4 * sigma_s),
            min(n, centro_s + 4 * sigma_s),
        )
        senal[idx] -= 0.22 * np.exp(
            -0.5 * ((idx - centro_s) / sigma_s) ** 2
        )

        # Segmento ST controlado.
        inicio_st = pico + int(round(0.08 * fs))
        fin_st = pico + int(round(0.12 * fs))
        senal[inicio_st:fin_st] += desviacion_st_mv

        # Onda T.
        centro_t = pico + int(0.24 * fs)
        sigma_t = max(1, int(0.045 * fs))
        idx = np.arange(
            max(0, centro_t - 4 * sigma_t),
            min(n, centro_t + 4 * sigma_t),
        )
        senal[idx] += 0.20 * np.exp(
            -0.5 * ((idx - centro_t) / sigma_t) ** 2
        )

    if defecto == "amplitud_extrema":
        senal *= 10.0

    if defecto == "tramo_plano":
        senal[: int(0.40 * len(senal))] = 0.45

    return senal


def guardar_registro(nombre: str, senal_ii: np.ndarray, fs: int = 500) -> None:
    """Guarda RESP en canal 0 e II en canal 1."""
    tiempo = np.arange(len(senal_ii), dtype=float) / fs
    respiracion = 0.05 * np.sin(2 * np.pi * 0.25 * tiempo)

    wfdb.wrsamp(
        record_name=nombre,
        fs=fs,
        units=["mV", "mV"],
        sig_name=["RESP", "II"],
        p_signal=np.column_stack([respiracion, senal_ii]),
        fmt=["16", "16"],
        write_dir=str(BASE),
    )


def crear_base_y_referencias() -> list[dict]:
    if BASE.exists():
        shutil.rmtree(BASE)
    BASE.mkdir(parents=True)

    casos: list[dict] = []
    fcs = [55, 60, 75, 90, 65, 80, 70, 85]
    ruidos = [0.001, 0.002, 0.004, 0.006, 0.003, 0.005, 0.007, 0.002]

    niveles = {
        "Normal": [0.00, 0.02, -0.02, 0.03],
        "Depresión ST": [-0.08, -0.12, -0.16, -0.20],
        "Elevación ST": [0.15, 0.18, 0.22, 0.26],
    }

    semilla = 100

    for etiqueta, valores in niveles.items():
        prefijo = {
            "Normal": "normal",
            "Depresión ST": "depresion",
            "Elevación ST": "elevacion",
        }[etiqueta]

        for i in range(8):
            nombre = f"{prefijo}_{i + 1:02d}"
            st = valores[i % len(valores)]

            senal = crear_ecg_controlado(
                desviacion_st_mv=st,
                fc_lpm=fcs[i],
                ruido_mv=ruidos[i],
                semilla=semilla,
            )
            semilla += 1
            guardar_registro(nombre, senal)

            casos.append({
                "registro": nombre,
                "etiqueta_referencia": etiqueta,
                "st_insertado_mv": st,
                "defecto": "",
            })

    defectos = [
        ("mala_linea_plana", "linea_plana"),
        ("mala_corta", "demasiado_corto"),
        ("mala_amplitud", "amplitud_extrema"),
        ("mala_tramo_plano", "tramo_plano"),
    ]

    for nombre, defecto in defectos:
        senal = crear_ecg_controlado(
            desviacion_st_mv=0.0,
            semilla=semilla,
            defecto=defecto,
        )
        semilla += 1
        guardar_registro(nombre, senal)

        casos.append({
            "registro": nombre,
            "etiqueta_referencia": "No evaluable",
            "st_insertado_mv": "",
            "defecto": defecto,
        })

    with REFERENCIAS.open("w", encoding="utf-8", newline="") as archivo:
        campos = [
            "registro",
            "etiqueta_referencia",
            "st_insertado_mv",
            "defecto",
        ]
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(casos)

    return casos


def ejecutar_validacion() -> None:
    casos = crear_base_y_referencias()

    configuracion_st = ConfiguracionST(
        referencia_inicio_ms=-120,
        referencia_fin_ms=-80,
        st_inicio_ms=80,
        st_fin_ms=120,
        umbral_depresion_mv=-0.05,
        umbral_elevacion_mv=0.10,
        max_desviacion_absoluta_mv=1.0,
    )

    filas_prediccion = []

    for caso in casos:
        resultado, _, _, _ = ejecutar_pipeline_con_calidad(
            BASE / caso["registro"],
            configuracion_st=configuracion_st,
        )

        filas_prediccion.append({
            "registro": caso["registro"],
            "etiqueta_referencia": caso["etiqueta_referencia"],
            "clasificacion_prototipo": resultado.clasificacion,
            "coincide": resultado.clasificacion == caso["etiqueta_referencia"],
            "nivel_calidad": resultado.nivel_calidad,
            "puntaje_calidad": resultado.puntaje_calidad,
            "requiere_revision": resultado.requiere_revision,
            "frecuencia_cardiaca_lpm": (
                "" if resultado.frecuencia_cardiaca_lpm is None
                else round(resultado.frecuencia_cardiaca_lpm, 4)
            ),
            "st_mediana_mv": (
                "" if resultado.st_mediana_mv is None
                else round(resultado.st_mediana_mv, 6)
            ),
            "errores_calidad": " | ".join(resultado.errores_calidad),
            "advertencias_calidad": " | ".join(
                resultado.advertencias_calidad
            ),
        })

    with PREDICCIONES.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=filas_prediccion[0].keys(),
        )
        escritor.writeheader()
        escritor.writerows(filas_prediccion)

    referencias = [f["etiqueta_referencia"] for f in filas_prediccion]
    predicciones = [f["clasificacion_prototipo"] for f in filas_prediccion]

    metricas = calcular_metricas(referencias, predicciones)
    guardar_metricas_json(metricas, METRICAS)
    graficar_matriz_confusion(metricas, MATRIZ)

    # En esta base controlada se espera clasificación perfecta.
    assert metricas.total == 28
    assert metricas.aciertos == 28
    assert metricas.exactitud_global == 1.0
    assert metricas.exactitud_evaluable == 1.0
    assert metricas.f1_macro == 1.0
    assert all(fila["coincide"] for fila in filas_prediccion)

    print("VALIDACIÓN CONTROLADA SUPERADA")
    print(f"Registros totales: {metricas.total}")
    print(f"Aciertos: {metricas.aciertos}")
    print(f"Exactitud global: {metricas.exactitud_global:.2%}")
    print(f"Cobertura: {metricas.cobertura:.2%}")
    print(
        "Exactitud entre registros evaluables: "
        f"{metricas.exactitud_evaluable:.2%}"
    )
    print(f"F1 macro: {metricas.f1_macro:.3f}")
    print(f"Referencias: {REFERENCIAS}")
    print(f"Predicciones: {PREDICCIONES}")
    print(f"Métricas: {METRICAS}")
    print(f"Matriz: {MATRIZ}")


if __name__ == "__main__":
    ejecutar_validacion()
