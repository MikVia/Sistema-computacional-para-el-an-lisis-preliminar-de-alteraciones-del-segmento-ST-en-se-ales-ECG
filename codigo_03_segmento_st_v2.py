"""
codigo_03_segmento_st_v2.py

Tercera etapa del proyecto:
- Medir la desviación del segmento ST a partir de picos R conocidos.
- Usar una referencia pre-R más corta que no incluya el pico R.
- Rechazar latidos incompletos o con datos no válidos.
- Resumir los latidos mediante mediana, que es más robusta ante atípicos.
- Clasificar únicamente como etiqueta computacional:
  Normal, Depresión ST o Elevación ST.

Importante:
La ventana R + 80 ms sigue siendo una aproximación temporal.
No equivale a detectar el punto J real.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ConfiguracionST:
    """Parámetros temporales y umbrales del análisis ST."""

    referencia_inicio_ms: float = -200.0
    referencia_fin_ms: float = -120.0
    st_inicio_ms: float = 80.0
    st_fin_ms: float = 120.0
    umbral_depresion_mv: float = -0.05
    umbral_elevacion_mv: float = 0.10
    max_desviacion_absoluta_mv: Optional[float] = 1.0


@dataclass
class ResultadoST:
    """Resultado estructurado del análisis del segmento ST."""

    desviaciones_mv: np.ndarray
    picos_validos: np.ndarray
    picos_rechazados: np.ndarray
    desviacion_media_mv: float
    desviacion_mediana_mv: float
    desviacion_estandar_mv: float
    clasificacion: str
    configuracion: ConfiguracionST


def validar_entrada(
    ecg_signal: Iterable[float],
    picos_r: Iterable[int],
    fs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Valida la señal, los picos R y la frecuencia de muestreo."""
    if fs < 100:
        raise ValueError("La frecuencia de muestreo debe ser de al menos 100 Hz.")

    senal = np.asarray(ecg_signal, dtype=float)
    picos = np.asarray(picos_r, dtype=int)

    if senal.ndim != 1:
        raise ValueError("La señal ECG debe ser un arreglo unidimensional.")

    if len(senal) == 0:
        raise ValueError("La señal ECG está vacía.")

    if not np.all(np.isfinite(senal)):
        raise ValueError("La señal ECG contiene NaN o infinitos.")

    if picos.ndim != 1:
        raise ValueError("Los picos R deben ser un arreglo unidimensional.")

    if len(picos) == 0:
        raise ValueError("No se proporcionaron picos R.")

    picos = np.unique(picos)

    return senal, picos


def ms_a_muestras(ms: float, fs: int) -> int:
    """Convierte milisegundos a muestras."""
    return int(round(ms / 1000.0 * fs))


def clasificar_desviacion(
    desviacion_mv: float,
    configuracion: ConfiguracionST,
) -> str:
    """Aplica las reglas internas del prototipo."""
    if desviacion_mv <= configuracion.umbral_depresion_mv:
        return "Depresión ST"

    if desviacion_mv >= configuracion.umbral_elevacion_mv:
        return "Elevación ST"

    return "Normal"


def analizar_segmento_st(
    ecg_signal: Iterable[float],
    picos_r: Iterable[int],
    fs: int,
    configuracion: Optional[ConfiguracionST] = None,
) -> ResultadoST:
    """
    Calcula la desviación ST latido por latido.

    La referencia se obtiene en una ventana previa al pico R.
    La ventana ST se obtiene después del pico R.
    Ambas posiciones son aproximaciones temporales.
    """
    senal, picos = validar_entrada(ecg_signal, picos_r, fs)
    cfg = configuracion or ConfiguracionST()

    ref_ini = ms_a_muestras(cfg.referencia_inicio_ms, fs)
    ref_fin = ms_a_muestras(cfg.referencia_fin_ms, fs)
    st_ini = ms_a_muestras(cfg.st_inicio_ms, fs)
    st_fin = ms_a_muestras(cfg.st_fin_ms, fs)

    if not ref_ini < ref_fin < 0:
        raise ValueError(
            "La ventana de referencia debe terminar antes del pico R."
        )

    if not 0 < st_ini < st_fin:
        raise ValueError(
            "La ventana ST debe comenzar y terminar después del pico R."
        )

    desviaciones = []
    validos = []
    rechazados = []

    for pico in picos:
        inicio_ref = pico + ref_ini
        fin_ref = pico + ref_fin
        inicio_st = pico + st_ini
        fin_st = pico + st_fin

        indices_validos = (
            0 <= inicio_ref < fin_ref <= len(senal)
            and 0 <= inicio_st < fin_st <= len(senal)
        )

        if not indices_validos:
            rechazados.append(int(pico))
            continue

        ventana_ref = senal[inicio_ref:fin_ref]
        ventana_st = senal[inicio_st:fin_st]

        if len(ventana_ref) == 0 or len(ventana_st) == 0:
            rechazados.append(int(pico))
            continue

        if (
            not np.all(np.isfinite(ventana_ref))
            or not np.all(np.isfinite(ventana_st))
        ):
            rechazados.append(int(pico))
            continue

        valor_ref = float(np.mean(ventana_ref))
        valor_st = float(np.mean(ventana_st))
        desviacion = valor_st - valor_ref

        limite = cfg.max_desviacion_absoluta_mv
        if limite is not None and abs(desviacion) > limite:
            rechazados.append(int(pico))
            continue

        desviaciones.append(desviacion)
        validos.append(int(pico))

    if len(desviaciones) == 0:
        raise RuntimeError(
            "No se obtuvieron latidos válidos para medir el segmento ST."
        )

    desviaciones_arr = np.asarray(desviaciones, dtype=float)
    mediana = float(np.median(desviaciones_arr))
    media = float(np.mean(desviaciones_arr))
    desviacion_estandar = float(np.std(desviaciones_arr, ddof=0))
    clasificacion = clasificar_desviacion(mediana, cfg)

    return ResultadoST(
        desviaciones_mv=desviaciones_arr,
        picos_validos=np.asarray(validos, dtype=int),
        picos_rechazados=np.asarray(rechazados, dtype=int),
        desviacion_media_mv=media,
        desviacion_mediana_mv=mediana,
        desviacion_estandar_mv=desviacion_estandar,
        clasificacion=clasificacion,
        configuracion=cfg,
    )


def graficar_analisis_st(
    ecg_signal: Iterable[float],
    resultado: ResultadoST,
    fs: int,
    ruta_salida: Optional[str | Path] = None,
    titulo: str = "Análisis del segmento ST",
    mostrar: bool = False,
):
    """Grafica la señal y marca las ventanas utilizadas."""
    senal = np.asarray(ecg_signal, dtype=float)
    tiempo = np.arange(len(senal), dtype=float) / fs
    cfg = resultado.configuracion

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(tiempo, senal, linewidth=1.0, label="ECG")

    for pico in resultado.picos_validos:
        ref_inicio = (pico + ms_a_muestras(cfg.referencia_inicio_ms, fs)) / fs
        ref_fin = (pico + ms_a_muestras(cfg.referencia_fin_ms, fs)) / fs
        st_inicio = (pico + ms_a_muestras(cfg.st_inicio_ms, fs)) / fs
        st_fin = (pico + ms_a_muestras(cfg.st_fin_ms, fs)) / fs

        ax.axvspan(ref_inicio, ref_fin, alpha=0.12)
        ax.axvspan(st_inicio, st_fin, alpha=0.20)

    ax.scatter(
        resultado.picos_validos / fs,
        senal[resultado.picos_validos],
        s=20,
        marker="o",
        label="Picos R",
        zorder=3,
    )

    ax.set_title(
        f"{titulo} | {resultado.clasificacion} | "
        f"mediana={resultado.desviacion_mediana_mv:+.3f} mV"
    )
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Amplitud (mV, en señales calibradas)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()

    if ruta_salida is not None:
        ruta = Path(ruta_salida)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, dpi=200, bbox_inches="tight")

    if mostrar:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax
