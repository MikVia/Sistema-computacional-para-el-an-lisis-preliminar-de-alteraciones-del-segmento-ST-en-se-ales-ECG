"""
codigo_01_ecg_simulacion_v2.py

Primera etapa del proyecto:
- Simular una señal ECG.
- Validar los parámetros de entrada.
- Comprobar que la señal generada es utilizable.
- Guardar una gráfica sin depender de una ventana interactiva.

Nota:
La amplitud de una señal sintética de NeuroKit2 se maneja como amplitud
relativa. No debe presentarse automáticamente como milivoltios.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np


def validar_parametros(
    duracion: float,
    frecuencia_muestreo: int,
    frecuencia_cardiaca: float,
    ruido: float,
) -> None:
    """Valida los parámetros básicos de la simulación."""
    if duracion <= 0:
        raise ValueError("La duración debe ser mayor que cero.")

    if frecuencia_muestreo < 100:
        raise ValueError(
            "La frecuencia de muestreo debe ser de al menos 100 Hz."
        )

    if not 20 <= frecuencia_cardiaca <= 240:
        raise ValueError(
            "La frecuencia cardíaca debe estar entre 20 y 240 lpm."
        )

    if ruido < 0:
        raise ValueError("El nivel de ruido no puede ser negativo.")


def simular_ecg(
    duracion: float = 10.0,
    frecuencia_muestreo: int = 1000,
    frecuencia_cardiaca: float = 70.0,
    ruido: float = 0.01,
    semilla: Optional[int] = 42,
) -> np.ndarray:
    """
    Genera una señal ECG sintética mediante NeuroKit2.

    Retorna
    -------
    numpy.ndarray
        Señal ECG simulada en amplitud relativa.
    """
    validar_parametros(
        duracion,
        frecuencia_muestreo,
        frecuencia_cardiaca,
        ruido,
    )

    senal = nk.ecg_simulate(
        duration=duracion,
        sampling_rate=frecuencia_muestreo,
        heart_rate=frecuencia_cardiaca,
        noise=ruido,
        random_state=semilla,
    )

    senal = np.asarray(senal, dtype=float)

    if senal.ndim != 1:
        raise RuntimeError("La señal simulada no tiene una sola dimensión.")

    if not np.all(np.isfinite(senal)):
        raise RuntimeError("La señal contiene valores NaN o infinitos.")

    return senal


def obtener_resumen(
    senal: np.ndarray,
    frecuencia_muestreo: int,
) -> dict[str, float]:
    """Calcula estadísticas básicas para verificar la señal."""
    if len(senal) == 0:
        raise ValueError("La señal está vacía.")

    return {
        "muestras": int(len(senal)),
        "duracion_s": len(senal) / frecuencia_muestreo,
        "media": float(np.mean(senal)),
        "desviacion_estandar": float(np.std(senal)),
        "minimo": float(np.min(senal)),
        "maximo": float(np.max(senal)),
    }


def graficar_ecg(
    senal: np.ndarray,
    frecuencia_muestreo: int,
    titulo: str = "ECG simulado",
    ruta_salida: Optional[str | Path] = None,
    mostrar: bool = False,
):
    """Genera la gráfica y opcionalmente la guarda en un archivo."""
    tiempo = np.arange(len(senal), dtype=float) / frecuencia_muestreo

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(tiempo, senal, linewidth=1.1)
    ax.set_title(titulo)
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Amplitud relativa (u.a.)")
    ax.grid(True, alpha=0.3, linestyle="--")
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
    duracion = 10.0
    fs = 1000
    fc = 70.0

    print("Iniciando simulación ECG...")

    senal = simular_ecg(
        duracion=duracion,
        frecuencia_muestreo=fs,
        frecuencia_cardiaca=fc,
        ruido=0.01,
        semilla=42,
    )

    resumen = obtener_resumen(senal, fs)

    print(f"Muestras generadas: {resumen['muestras']}")
    print(f"Duración calculada: {resumen['duracion_s']:.2f} s")
    print(f"Frecuencia de muestreo: {fs} Hz")
    print(f"Frecuencia cardíaca solicitada: {fc:.1f} lpm")
    print(f"Amplitud mínima: {resumen['minimo']:.4f}")
    print(f"Amplitud máxima: {resumen['maximo']:.4f}")

    graficar_ecg(
        senal,
        frecuencia_muestreo=fs,
        titulo=f"ECG simulado - {fc:.0f} lpm",
        ruta_salida="resultado_prueba_01.png",
        mostrar=False,
    )

    print("Gráfica guardada en resultado_prueba_01.png")


if __name__ == "__main__":
    main()
