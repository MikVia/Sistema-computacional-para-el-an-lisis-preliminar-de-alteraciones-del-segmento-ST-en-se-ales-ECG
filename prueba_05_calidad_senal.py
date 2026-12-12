"""
prueba_05_calidad_senal.py

Pruebas de calidad:
- señal limpia,
- ruido de alta frecuencia,
- línea plana,
- saturación,
- intervalos RR irregulares,
- mediciones ST atípicas,
- bloqueo del pipeline para una señal no utilizable.
"""

from __future__ import annotations

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ_PROYECTO / "resultados"
DATOS_GENERADOS_DIR = RAIZ_PROYECTO / "datos_prueba_generados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
DATOS_GENERADOS_DIR.mkdir(parents=True, exist_ok=True)
import csv
import shutil

import matplotlib.pyplot as plt
import numpy as np
import wfdb

from codigo_05_calidad_senal import evaluar_calidad_senal
from codigo_04_pipeline_wfdb_v3_calidad import (
    ejecutar_pipeline_con_calidad,
    guardar_resultado_calidad_json,
)


BASE = DATOS_GENERADOS_DIR / "registros_calidad_prueba"


def crear_ecg_sencillo(
    fs: int = 500,
    duracion_s: int = 20,
    fc_lpm: int = 60,
    ruido_mv: float = 0.002,
    semilla: int = 55,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(semilla)
    n = fs * duracion_s
    senal = rng.normal(0.0, ruido_mv, n)

    periodo = 60.0 / fc_lpm
    tiempos = np.arange(1.0, duracion_s - 0.5, periodo)
    picos = np.asarray(np.round(tiempos * fs), dtype=int)

    for pico in picos:
        # P
        cp = pico - int(0.18 * fs)
        sp = max(1, int(0.025 * fs))
        idx = np.arange(max(0, cp - 4*sp), min(n, cp + 4*sp))
        senal[idx] += 0.10 * np.exp(-0.5 * ((idx - cp) / sp) ** 2)

        # Q
        cq = pico - int(0.025 * fs)
        sq = max(1, int(0.008 * fs))
        idx = np.arange(max(0, cq - 4*sq), min(n, cq + 4*sq))
        senal[idx] -= 0.15 * np.exp(-0.5 * ((idx - cq) / sq) ** 2)

        # R
        sr = max(1, int(0.010 * fs))
        idx = np.arange(max(0, pico - 4*sr), min(n, pico + 4*sr))
        senal[idx] += 1.0 * np.exp(-0.5 * ((idx - pico) / sr) ** 2)

        # S
        cs = pico + int(0.028 * fs)
        ss = max(1, int(0.010 * fs))
        idx = np.arange(max(0, cs - 4*ss), min(n, cs + 4*ss))
        senal[idx] -= 0.22 * np.exp(-0.5 * ((idx - cs) / ss) ** 2)

        # T
        ct = pico + int(0.24 * fs)
        st = max(1, int(0.045 * fs))
        idx = np.arange(max(0, ct - 4*st), min(n, ct + 4*st))
        senal[idx] += 0.20 * np.exp(-0.5 * ((idx - ct) / st) ** 2)

    return senal, picos


def guardar_wfdb(nombre: str, senal: np.ndarray, fs: int = 500) -> Path:
    BASE.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        record_name=nombre,
        fs=fs,
        units=["mV"],
        sig_name=["II"],
        p_signal=senal.reshape(-1, 1),
        fmt=["16"],
        write_dir=str(BASE),
    )
    return BASE / nombre


def ejecutar_pruebas() -> None:
    fs = 500
    senal_limpia, picos = crear_ecg_sencillo(fs=fs)

    resultados = []

    # 1. Señal limpia.
    limpia = evaluar_calidad_senal(
        senal_limpia,
        fs=fs,
        picos_r=picos,
        desviaciones_st_mv=np.zeros(len(picos)),
    )
    assert limpia.nivel == "Aceptable", limpia
    resultados.append(("limpia", limpia))

    # 2. Ruido de alta frecuencia: debe pedir revisión o rechazar.
    rng = np.random.default_rng(77)
    ruido_hf = 0.35 * rng.normal(size=len(senal_limpia))
    senal_ruidosa = senal_limpia + ruido_hf
    ruidosa = evaluar_calidad_senal(
        senal_ruidosa,
        fs=fs,
        picos_r=picos,
    )
    assert ruidosa.nivel in {"Revisar", "No utilizable"}, ruidosa
    assert ruidosa.requiere_revision
    resultados.append(("ruidosa", ruidosa))

    # 3. Línea plana.
    linea_plana = np.zeros(fs * 20)
    plana = evaluar_calidad_senal(linea_plana, fs=fs)
    assert plana.nivel == "No utilizable", plana
    assert not plana.utilizable
    resultados.append(("linea_plana", plana))

    # 4. Saturación: recorte de la señal en límites fijos.
    senal_saturada = np.clip(senal_limpia, -0.10, 0.20)
    saturada = evaluar_calidad_senal(
        senal_saturada,
        fs=fs,
        picos_r=picos,
    )
    assert saturada.nivel == "No utilizable", saturada
    resultados.append(("saturada", saturada))

    # 5. RR irregulares: conservar la señal, cambiar picos.
    rr_muestras = np.array(
        [500, 500, 500, 160, 840, 500, 500, 500, 500, 500, 500, 500],
        dtype=int,
    )
    picos_irregulares = np.cumsum(rr_muestras)
    picos_irregulares = picos_irregulares[
        picos_irregulares < len(senal_limpia)
    ]
    irregular = evaluar_calidad_senal(
        senal_limpia,
        fs=fs,
        picos_r=picos_irregulares,
    )
    assert irregular.nivel in {"Revisar", "No utilizable"}, irregular
    assert irregular.requiere_revision
    resultados.append(("rr_irregular", irregular))

    # 6. ST con varios valores atípicos.
    st = np.array(
        [0.00, 0.01, -0.01, 0.00, 0.01, 0.00, 0.55, -0.60, 0.00, 0.01]
    )
    atipicos = evaluar_calidad_senal(
        senal_limpia,
        fs=fs,
        picos_r=picos,
        desviaciones_st_mv=st,
    )
    assert atipicos.nivel == "Revisar", atipicos
    assert atipicos.fraccion_atipicos_st is not None
    assert atipicos.fraccion_atipicos_st >= 0.15
    resultados.append(("st_atipicos", atipicos))

    # 7. Integración: una línea plana WFDB no debe clasificarse.
    if BASE.exists():
        shutil.rmtree(BASE)
    ruta_plana = guardar_wfdb("wfdb_linea_plana", linea_plana, fs)
    pipeline_plano, _, _, _ = ejecutar_pipeline_con_calidad(ruta_plana)
    assert pipeline_plano.clasificacion == "No evaluable"
    assert pipeline_plano.nivel_calidad == "No utilizable"

    json_pipeline = RESULTADOS_DIR / "resultado_prueba_05_pipeline_no_evaluable.json"
    guardar_resultado_calidad_json(pipeline_plano, json_pipeline)

    # CSV de resultados.
    csv_path = RESULTADOS_DIR / "resultado_prueba_05_resumen.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as archivo:
        campos = [
            "caso", "nivel", "puntaje", "utilizable",
            "requiere_revision", "rango_mv",
            "fraccion_linea_plana", "fraccion_saturacion",
            "razon_potencia_ruido", "deriva_linea_base_mv",
            "rr_cv", "fraccion_atipicos_st",
            "errores", "advertencias",
        ]
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()

        for caso, r in resultados:
            escritor.writerow({
                "caso": caso,
                "nivel": r.nivel,
                "puntaje": r.puntaje,
                "utilizable": r.utilizable,
                "requiere_revision": r.requiere_revision,
                "rango_mv": round(r.rango_mv, 6),
                "fraccion_linea_plana": round(r.fraccion_linea_plana, 6),
                "fraccion_saturacion": round(r.fraccion_saturacion, 6),
                "razon_potencia_ruido": round(r.razon_potencia_ruido, 6),
                "deriva_linea_base_mv": round(r.deriva_linea_base_mv, 6),
                "rr_cv": "" if r.rr_cv is None else round(r.rr_cv, 6),
                "fraccion_atipicos_st": (
                    "" if r.fraccion_atipicos_st is None
                    else round(r.fraccion_atipicos_st, 6)
                ),
                "errores": " | ".join(r.errores),
                "advertencias": " | ".join(r.advertencias),
            })

    # Gráfica sencilla del puntaje por caso.
    nombres = [caso for caso, _ in resultados]
    puntajes = [r.puntaje for _, r in resultados]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    barras = ax.bar(nombres, puntajes)
    ax.set_title("Puntaje técnico de calidad por caso de prueba")
    ax.set_xlabel("Caso")
    ax.set_ylabel("Puntaje de calidad")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=20)

    for barra, valor in zip(barras, puntajes):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            valor + 2,
            str(valor),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    grafica = RESULTADOS_DIR / "resultado_prueba_05_calidad.png"
    fig.savefig(grafica, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("PRUEBAS DE CALIDAD DE SEÑAL SUPERADAS")
    for caso, r in resultados:
        print(
            f"{caso}: nivel={r.nivel}, puntaje={r.puntaje}, "
            f"ruido={r.razon_potencia_ruido:.3f}, "
            f"plana={r.fraccion_linea_plana:.1%}, "
            f"saturación={r.fraccion_saturacion:.1%}"
        )
    print(f"Pipeline bloqueado: {pipeline_plano.clasificacion}")
    print(f"Resumen: {csv_path}")
    print(f"Gráfica: {grafica}")
    print(f"JSON no evaluable: {json_pipeline}")


if __name__ == "__main__":
    ejecutar_pruebas()
