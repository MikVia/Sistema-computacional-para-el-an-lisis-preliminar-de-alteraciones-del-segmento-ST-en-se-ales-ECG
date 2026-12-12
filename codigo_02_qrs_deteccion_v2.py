"""
codigo_02_qrs_deteccion_v2.py

Segunda etapa del proyecto:
- Limpiar una señal ECG.
- Detectar picos R.
- Calcular intervalos RR y frecuencia cardíaca.
- Validar que los picos detectados sean utilizables.

La función no llama "punto J" a una posición fija posterior al pico R.
La localización real del punto J se implementará en una etapa posterior.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np


@dataclass
class ResultadoQRS:
    """Resultado estructurado de la detección de picos R."""

    senal_limpia: np.ndarray
    picos_r: np.ndarray
    intervalos_rr_s: np.ndarray
    frecuencia_cardiaca_lpm: float
    metodo: str


def validar_senal(ecg_signal: Iterable[float], fs: int) -> np.ndarray:
    """Convierte y valida una señal ECG."""
    if fs < 100:
        raise ValueError("La frecuencia de muestreo debe ser de al menos 100 Hz.")

    senal = np.asarray(ecg_signal, dtype=float)

    if senal.ndim != 1:
        raise ValueError("La señal ECG debe ser un arreglo unidimensional.")

    if len(senal) < fs * 2:
        raise ValueError("La señal debe contener al menos 2 segundos de datos.")

    if not np.all(np.isfinite(senal)):
        raise ValueError("La señal contiene valores NaN o infinitos.")

    if np.std(senal) < 1e-8:
        raise ValueError("La señal no contiene variación suficiente.")

    return senal


def limpiar_ecg(
    ecg_signal: Iterable[float],
    fs: int,
    metodo_limpieza: str = "neurokit",
) -> np.ndarray:
    """Limpia la señal ECG con un método explícito de NeuroKit2."""
    senal = validar_senal(ecg_signal, fs)

    limpia = nk.ecg_clean(
        senal,
        sampling_rate=fs,
        method=metodo_limpieza,
    )
    limpia = np.asarray(limpia, dtype=float)

    if len(limpia) != len(senal):
        raise RuntimeError("La señal limpia cambió inesperadamente de longitud.")

    if not np.all(np.isfinite(limpia)):
        raise RuntimeError("La limpieza produjo valores no finitos.")

    return limpia


def depurar_picos_r(
    picos_r: Iterable[int],
    longitud_senal: int,
    fs: int,
    periodo_refractario_ms: float = 250.0,
) -> np.ndarray:
    """
    Elimina índices inválidos, repetidos o demasiado cercanos.

    El periodo refractario evita conservar dos detecciones dentro de un
    intervalo físicamente poco probable para este prototipo.
    """
    picos = np.asarray(picos_r, dtype=int)
    picos = np.unique(picos[(picos >= 0) & (picos < longitud_senal)])

    if len(picos) == 0:
        return picos

    separacion_minima = max(1, int(periodo_refractario_ms / 1000.0 * fs))
    depurados = [int(picos[0])]

    for pico in picos[1:]:
        if pico - depurados[-1] >= separacion_minima:
            depurados.append(int(pico))

    return np.asarray(depurados, dtype=int)


def calcular_frecuencia_cardiaca(
    picos_r: Iterable[int],
    fs: int,
) -> tuple[np.ndarray, float]:
    """Calcula intervalos RR y frecuencia cardíaca promedio."""
    picos = np.asarray(picos_r, dtype=int)

    if len(picos) < 2:
        raise ValueError(
            "Se necesitan al menos dos picos R para calcular la frecuencia cardíaca."
        )

    rr = np.diff(picos) / float(fs)

    if np.any(rr <= 0):
        raise ValueError("Los intervalos RR deben ser positivos.")

    fc = 60.0 / np.mean(rr)
    return rr, float(fc)


def detectar_picos_r(
    ecg_signal: Iterable[float],
    fs: int = 1000,
    metodo_deteccion: str = "neurokit",
    metodo_limpieza: str = "neurokit",
    periodo_refractario_ms: float = 250.0,
) -> ResultadoQRS:
    """
    Limpia la señal, detecta picos R y calcula la frecuencia cardíaca.

    Parámetros
    ----------
    metodo_deteccion:
        Método aceptado por nk.ecg_peaks(), por ejemplo:
        "neurokit", "pantompkins1985" o "hamilton2002".
    """
    limpia = limpiar_ecg(
        ecg_signal,
        fs=fs,
        metodo_limpieza=metodo_limpieza,
    )

    _, info = nk.ecg_peaks(
        limpia,
        sampling_rate=fs,
        method=metodo_deteccion,
        correct_artifacts=False,
    )

    picos = info.get("ECG_R_Peaks", np.array([], dtype=int))
    picos = depurar_picos_r(
        picos,
        longitud_senal=len(limpia),
        fs=fs,
        periodo_refractario_ms=periodo_refractario_ms,
    )

    if len(picos) < 2:
        raise RuntimeError(
            "No se detectaron suficientes picos R para analizar la señal."
        )

    rr, fc = calcular_frecuencia_cardiaca(picos, fs)

    return ResultadoQRS(
        senal_limpia=limpia,
        picos_r=picos,
        intervalos_rr_s=rr,
        frecuencia_cardiaca_lpm=fc,
        metodo=metodo_deteccion,
    )


def graficar_deteccion(
    ecg_original: Iterable[float],
    resultado: ResultadoQRS,
    fs: int,
    ruta_salida: Optional[str | Path] = None,
    titulo: str = "Detección de picos R",
    mostrar: bool = False,
):
    """Grafica la señal limpia y marca los picos R detectados."""
    original = validar_senal(ecg_original, fs)
    tiempo = np.arange(len(original), dtype=float) / fs

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(
        tiempo,
        resultado.senal_limpia,
        linewidth=1.0,
        label="ECG limpio",
    )
    ax.scatter(
        resultado.picos_r / fs,
        resultado.senal_limpia[resultado.picos_r],
        s=24,
        marker="o",
        label="Picos R",
        zorder=3,
    )
    ax.set_title(
        f"{titulo} | {resultado.frecuencia_cardiaca_lpm:.1f} lpm"
    )
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Amplitud relativa (u.a.)")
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


def main() -> None:
    fs = 500
    duracion = 15
    fc_objetivo = 72

    senal = nk.ecg_simulate(
        duration=duracion,
        sampling_rate=fs,
        heart_rate=fc_objetivo,
        noise=0.02,
        random_state=42,
    )

    resultado = detectar_picos_r(
        senal,
        fs=fs,
        metodo_deteccion="neurokit",
    )

    print(f"Picos R detectados: {len(resultado.picos_r)}")
    print(
        "Frecuencia cardíaca calculada: "
        f"{resultado.frecuencia_cardiaca_lpm:.2f} lpm"
    )
    print(
        "Intervalo RR promedio: "
        f"{np.mean(resultado.intervalos_rr_s):.3f} s"
    )

    graficar_deteccion(
        senal,
        resultado,
        fs=fs,
        ruta_salida="resultado_prueba_02_limpia.png",
        titulo="Detección de picos R en señal simulada",
        mostrar=False,
    )


if __name__ == "__main__":
    main()
