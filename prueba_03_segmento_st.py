"""
prueba_03_segmento_st.py

Pruebas controladas de la medición ST.

Estas pruebas aíslan la medición del detector de picos R:
los picos se conocen de antemano y la desviación ST se inserta
artificialmente en ventanas precisas.
"""

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ_PROYECTO / "resultados"
DATOS_GENERADOS_DIR = RAIZ_PROYECTO / "datos_prueba_generados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
DATOS_GENERADOS_DIR.mkdir(parents=True, exist_ok=True)
import csv

import numpy as np

from codigo_03_segmento_st_v3 import (
    ConfiguracionST,
    analizar_segmento_st,
    graficar_analisis_st,
)


def crear_ecg_controlado(
    desviacion_st_mv: float,
    fs: int = 500,
    duracion_s: int = 12,
    frecuencia_cardiaca_lpm: int = 60,
    ruido_mv: float = 0.003,
    semilla: int = 42,
    atipico_mv: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Crea una señal sintética sencilla con picos R conocidos.

    La señal no intenta reproducir toda la fisiología del ECG.
    Su propósito es comprobar matemáticamente las ventanas del algoritmo.
    """
    rng = np.random.default_rng(semilla)
    n = fs * duracion_s
    senal = rng.normal(0.0, ruido_mv, n)

    periodo_s = 60.0 / frecuencia_cardiaca_lpm
    tiempos_r = np.arange(1.0, duracion_s - 0.5, periodo_s)
    picos_r = np.asarray(np.round(tiempos_r * fs), dtype=int)

    for indice, pico in enumerate(picos_r):
        # QRS triangular sencillo alrededor de R.
        ancho = int(0.04 * fs)
        for k in range(-ancho, ancho + 1):
            pos = pico + k
            if 0 <= pos < n:
                senal[pos] += 1.0 * (1.0 - abs(k) / (ancho + 1))

        # Onda T suave, fuera de la ventana ST probada.
        centro_t = pico + int(0.24 * fs)
        ancho_t = int(0.05 * fs)
        indices = np.arange(max(0, centro_t - 3 * ancho_t),
                            min(n, centro_t + 3 * ancho_t))
        senal[indices] += 0.18 * np.exp(
            -0.5 * ((indices - centro_t) / ancho_t) ** 2
        )

        # Desviación controlada en R + 80 ms a R + 120 ms.
        inicio_st = pico + int(round(0.08 * fs))
        fin_st = pico + int(round(0.12 * fs))
        senal[inicio_st:fin_st] += desviacion_st_mv

    # Inyectar un único latido atípico para comprobar la mediana.
    if atipico_mv is not None and len(picos_r) >= 3:
        pico = picos_r[len(picos_r) // 2]
        inicio_st = pico + int(round(0.08 * fs))
        fin_st = pico + int(round(0.12 * fs))
        senal[inicio_st:fin_st] += atipico_mv

    return senal, picos_r


def comprobar_caso(
    nombre: str,
    desviacion_insertada: float,
    clase_esperada: str,
    tolerancia: float = 0.012,
    atipico_mv: float | None = None,
):
    fs = 500
    senal, picos = crear_ecg_controlado(
        desviacion_st_mv=desviacion_insertada,
        fs=fs,
        atipico_mv=atipico_mv,
        semilla=100,
    )

    resultado = analizar_segmento_st(
        senal,
        picos,
        fs=fs,
        configuracion=ConfiguracionST(
            referencia_inicio_ms=-120,
            referencia_fin_ms=-80,
            st_inicio_ms=80,
            st_fin_ms=120,
            umbral_depresion_mv=-0.05,
            umbral_elevacion_mv=0.10,
            max_desviacion_absoluta_mv=1.0,
        ),
    )

    assert resultado.clasificacion == clase_esperada, (
        f"{nombre}: se esperaba {clase_esperada} y se obtuvo "
        f"{resultado.clasificacion}."
    )

    assert abs(
        resultado.desviacion_mediana_mv - desviacion_insertada
    ) <= tolerancia, (
        f"{nombre}: desviación insertada={desviacion_insertada:+.3f}, "
        f"medida={resultado.desviacion_mediana_mv:+.3f}."
    )

    salida = RESULTADOS_DIR / f"resultado_prueba_03_{nombre}.png"
    graficar_analisis_st(
        senal,
        resultado,
        fs=fs,
        ruta_salida=salida,
        titulo=f"Caso controlado: {nombre}",
        mostrar=False,
    )

    assert salida.exists() and salida.stat().st_size > 0

    return {
        "caso": nombre,
        "insertada_mv": desviacion_insertada,
        "media_mv": resultado.desviacion_media_mv,
        "mediana_mv": resultado.desviacion_mediana_mv,
        "desviacion_estandar_mv": resultado.desviacion_estandar_mv,
        "clasificacion": resultado.clasificacion,
        "latidos_validos": len(resultado.picos_validos),
        "latidos_rechazados": len(resultado.picos_rechazados),
        "grafica": str(salida),
    }


def ejecutar_pruebas() -> None:
    resultados = []

    resultados.append(
        comprobar_caso(
            nombre="normal",
            desviacion_insertada=0.00,
            clase_esperada="Normal",
        )
    )

    resultados.append(
        comprobar_caso(
            nombre="depresion",
            desviacion_insertada=-0.08,
            clase_esperada="Depresión ST",
        )
    )

    resultados.append(
        comprobar_caso(
            nombre="elevacion",
            desviacion_insertada=0.15,
            clase_esperada="Elevación ST",
        )
    )

    # Prueba de robustez:
    # un solo latido tiene una desviación adicional alta,
    # pero la mediana debe conservar la clase normal.
    robusto = comprobar_caso(
        nombre="normal_con_atipico",
        desviacion_insertada=0.00,
        clase_esperada="Normal",
        atipico_mv=0.50,
    )
    resultados.append(robusto)

    # Prueba de latidos de borde: deben rechazarse sin detener el análisis.
    fs = 500
    senal, picos = crear_ecg_controlado(0.0, fs=fs)
    picos_con_bordes = np.concatenate(([20], picos, [len(senal) - 20]))
    resultado_bordes = analizar_segmento_st(
        senal,
        picos_con_bordes,
        fs=fs,
    )
    assert len(resultado_bordes.picos_rechazados) >= 2, (
        "No se rechazaron correctamente los picos cercanos a los bordes."
    )

    # Guardar resumen CSV.
    csv_path = RESULTADOS_DIR / "resultado_prueba_03_resumen.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=resultados[0].keys(),
        )
        escritor.writeheader()
        escritor.writerows(resultados)

    print("PRUEBAS DEL SEGMENTO ST SUPERADAS")
    for fila in resultados:
        print(
            f"{fila['caso']}: insertada={fila['insertada_mv']:+.3f} mV, "
            f"mediana={fila['mediana_mv']:+.3f} mV, "
            f"clase={fila['clasificacion']}"
        )
    print(f"Resumen: {csv_path}")


if __name__ == "__main__":
    ejecutar_pruebas()
