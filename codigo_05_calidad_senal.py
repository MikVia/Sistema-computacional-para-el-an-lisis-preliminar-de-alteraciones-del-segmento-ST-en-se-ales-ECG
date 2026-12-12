"""
codigo_05_calidad_senal.py

Quinta etapa del proyecto:
- Evaluar la calidad técnica de una señal ECG antes de clasificar el ST.
- Detectar señales demasiado cortas, planas, saturadas o muy ruidosas.
- Revisar la regularidad de los intervalos RR.
- Revisar la consistencia de las mediciones ST.

Los umbrales de este módulo son reglas de ingeniería para el prototipo.
No representan una certificación clínica.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class ConfiguracionCalidad:
    """Umbrales transparentes para evaluar la señal."""

    duracion_minima_s: float = 5.0
    rango_minimo_mv: float = 0.05
    rango_maximo_mv: float = 8.0

    delta_linea_plana_mv: float = 1e-5
    fraccion_linea_plana_advertencia: float = 0.02
    fraccion_linea_plana_rechazo: float = 0.20

    fraccion_saturacion_advertencia: float = 0.01
    fraccion_saturacion_rechazo: float = 0.05

    razon_ruido_advertencia: float = 0.20
    razon_ruido_rechazo: float = 0.50

    deriva_advertencia_mv: float = 0.35
    deriva_rechazo_mv: float = 1.00

    rr_cv_advertencia: float = 0.20
    rr_fuera_rango_rechazo: float = 0.10

    fraccion_atipicos_st_advertencia: float = 0.15


@dataclass
class ResultadoCalidad:
    """Resumen de calidad de señal y consistencia."""

    nivel: str
    puntaje: int
    utilizable: bool
    requiere_revision: bool

    duracion_s: float
    rango_mv: float
    fraccion_no_finita: float
    fraccion_linea_plana: float
    fraccion_saturacion: float
    razon_potencia_ruido: float
    deriva_linea_base_mv: float

    frecuencia_cardiaca_lpm: Optional[float]
    rr_cv: Optional[float]
    fraccion_rr_fuera_rango: Optional[float]
    fraccion_atipicos_st: Optional[float]

    errores: list[str]
    advertencias: list[str]


def _media_movil(senal: np.ndarray, ventana: int) -> np.ndarray:
    """Media móvil con salida del mismo tamaño."""
    ventana = max(1, min(int(ventana), len(senal)))
    kernel = np.ones(ventana, dtype=float) / ventana
    return np.convolve(senal, kernel, mode="same")


def _calcular_razon_ruido(senal: np.ndarray, fs: int) -> float:
    """
    Estima la fracción de potencia entre 40 Hz y 100 Hz.

    No sustituye un índice clínico de calidad. Se usa para detectar
    contaminación de alta frecuencia en las pruebas del prototipo.
    """
    if len(senal) < fs:
        return 0.0

    centrada = senal - np.mean(senal)
    ventana = np.hanning(len(centrada))
    espectro = np.fft.rfft(centrada * ventana)
    frecuencias = np.fft.rfftfreq(len(centrada), d=1.0 / fs)
    potencia = np.abs(espectro) ** 2

    limite_superior = min(100.0, fs / 2.0)
    banda_total = (frecuencias >= 0.5) & (frecuencias <= limite_superior)
    banda_ruido = (frecuencias >= 40.0) & (frecuencias <= limite_superior)

    potencia_total = float(np.sum(potencia[banda_total]))
    if potencia_total <= 0:
        return 0.0

    return float(np.sum(potencia[banda_ruido]) / potencia_total)


def _calcular_deriva(senal: np.ndarray, fs: int) -> float:
    """Estima la excursión de la línea base con una media móvil de 2 s."""
    ventana = max(3, int(round(2.0 * fs)))
    base = _media_movil(senal, ventana)

    # Se evita el borde afectado por el relleno de la convolución.
    margen = min(len(base) // 4, ventana // 2)
    if margen > 0 and len(base) > 2 * margen:
        base = base[margen:-margen]

    if len(base) == 0:
        return 0.0

    p5, p95 = np.percentile(base, [5, 95])
    return float(p95 - p5)


def _analizar_rr(
    picos_r: Optional[Iterable[int]],
    fs: int,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Calcula frecuencia cardíaca, CV de RR y fracción de RR imposibles."""
    if picos_r is None:
        return None, None, None

    picos = np.asarray(picos_r, dtype=int)
    picos = np.unique(picos)

    if len(picos) < 3:
        return None, None, None

    rr = np.diff(picos) / float(fs)
    rr = rr[rr > 0]

    if len(rr) < 2:
        return None, None, None

    media_rr = float(np.mean(rr))
    fc = 60.0 / media_rr
    rr_cv = float(np.std(rr) / media_rr) if media_rr > 0 else None
    fuera = float(np.mean((rr < 0.25) | (rr > 2.5)))

    return fc, rr_cv, fuera


def _fraccion_atipicos_mad(
    desviaciones_st_mv: Optional[Iterable[float]],
) -> Optional[float]:
    """Calcula atípicos ST mediante desviación absoluta mediana."""
    if desviaciones_st_mv is None:
        return None

    valores = np.asarray(desviaciones_st_mv, dtype=float)
    valores = valores[np.isfinite(valores)]

    if len(valores) < 5:
        return 0.0

    mediana = np.median(valores)
    mad = np.median(np.abs(valores - mediana))

    if mad < 1e-12:
        return float(np.mean(np.abs(valores - mediana) > 0.05))

    z_robusto = 0.6745 * (valores - mediana) / mad
    return float(np.mean(np.abs(z_robusto) > 3.5))


def evaluar_calidad_senal(
    ecg_signal_mv: Iterable[float],
    fs: int,
    picos_r: Optional[Iterable[int]] = None,
    desviaciones_st_mv: Optional[Iterable[float]] = None,
    configuracion: Optional[ConfiguracionCalidad] = None,
) -> ResultadoCalidad:
    """
    Evalúa la calidad técnica de la señal.

    Niveles:
    - Aceptable: no se detectaron problemas relevantes.
    - Revisar: puede procesarse, pero requiere inspección.
    - No utilizable: no debe emitirse clasificación ST.
    """
    cfg = configuracion or ConfiguracionCalidad()

    if fs < 100:
        raise ValueError("La frecuencia de muestreo debe ser de al menos 100 Hz.")

    senal = np.asarray(ecg_signal_mv, dtype=float)
    if senal.ndim != 1 or len(senal) == 0:
        raise ValueError("La señal debe ser un arreglo unidimensional no vacío.")

    duracion = len(senal) / float(fs)
    mascara_finita = np.isfinite(senal)
    fraccion_no_finita = float(1.0 - np.mean(mascara_finita))

    errores: list[str] = []
    advertencias: list[str] = []

    if fraccion_no_finita > 0:
        errores.append("La señal contiene valores NaN o infinitos.")
        senal_trabajo = np.nan_to_num(senal, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        senal_trabajo = senal

    if duracion < cfg.duracion_minima_s:
        errores.append(
            f"La duración ({duracion:.2f} s) es menor que "
            f"{cfg.duracion_minima_s:.1f} s."
        )

    minimo = float(np.min(senal_trabajo))
    maximo = float(np.max(senal_trabajo))
    rango = maximo - minimo

    if rango < cfg.rango_minimo_mv:
        errores.append(
            f"El rango de amplitud ({rango:.4f} mV) es demasiado pequeño."
        )
    elif rango > cfg.rango_maximo_mv:
        errores.append(
            f"El rango de amplitud ({rango:.3f} mV) es excesivo."
        )

    diferencias = np.abs(np.diff(senal_trabajo))
    fraccion_plana = (
        float(np.mean(diferencias <= cfg.delta_linea_plana_mv))
        if len(diferencias) > 0 else 1.0
    )

    if fraccion_plana >= cfg.fraccion_linea_plana_rechazo:
        errores.append(
            f"Se detectó línea plana en {fraccion_plana:.1%} de la señal."
        )
    elif fraccion_plana >= cfg.fraccion_linea_plana_advertencia:
        advertencias.append(
            f"Se detectaron tramos planos en {fraccion_plana:.1%} de la señal."
        )

    tolerancia_extremo = max(1e-8, rango * 1e-6)
    en_minimo = np.isclose(senal_trabajo, minimo, atol=tolerancia_extremo)
    en_maximo = np.isclose(senal_trabajo, maximo, atol=tolerancia_extremo)
    fraccion_saturacion = float(np.mean(en_minimo | en_maximo))

    if fraccion_saturacion >= cfg.fraccion_saturacion_rechazo:
        errores.append(
            f"Se detectó saturación en {fraccion_saturacion:.1%} de las muestras."
        )
    elif fraccion_saturacion >= cfg.fraccion_saturacion_advertencia:
        advertencias.append(
            f"Posible saturación en {fraccion_saturacion:.1%} de las muestras."
        )

    razon_ruido = _calcular_razon_ruido(senal_trabajo, fs)
    if razon_ruido >= cfg.razon_ruido_rechazo:
        errores.append(
            f"La razón de potencia de alta frecuencia es elevada "
            f"({razon_ruido:.3f})."
        )
    elif razon_ruido >= cfg.razon_ruido_advertencia:
        advertencias.append(
            f"La señal presenta ruido de alta frecuencia "
            f"({razon_ruido:.3f})."
        )

    deriva = _calcular_deriva(senal_trabajo, fs)
    if deriva >= cfg.deriva_rechazo_mv:
        errores.append(
            f"La deriva estimada de línea base es excesiva ({deriva:.3f} mV)."
        )
    elif deriva >= cfg.deriva_advertencia_mv:
        advertencias.append(
            f"La deriva estimada de línea base es alta ({deriva:.3f} mV)."
        )

    fc, rr_cv, fraccion_rr_fuera = _analizar_rr(picos_r, fs)
    if fraccion_rr_fuera is not None:
        if fraccion_rr_fuera >= cfg.rr_fuera_rango_rechazo:
            errores.append(
                f"{fraccion_rr_fuera:.1%} de los intervalos RR están fuera "
                "del rango técnico aceptado."
            )
        elif rr_cv is not None and rr_cv >= cfg.rr_cv_advertencia:
            advertencias.append(
                f"Los intervalos RR presentan alta variación (CV={rr_cv:.3f})."
            )

    fraccion_atipicos = _fraccion_atipicos_mad(desviaciones_st_mv)
    if (
        fraccion_atipicos is not None
        and fraccion_atipicos >= cfg.fraccion_atipicos_st_advertencia
    ):
        advertencias.append(
            f"Se detectaron mediciones ST atípicas en "
            f"{fraccion_atipicos:.1%} de los latidos."
        )

    if errores:
        nivel = "No utilizable"
        utilizable = False
        requiere_revision = True
    elif advertencias:
        nivel = "Revisar"
        utilizable = True
        requiere_revision = True
    else:
        nivel = "Aceptable"
        utilizable = True
        requiere_revision = False

    puntaje = max(0, min(100, 100 - 30 * len(errores) - 8 * len(advertencias)))

    return ResultadoCalidad(
        nivel=nivel,
        puntaje=puntaje,
        utilizable=utilizable,
        requiere_revision=requiere_revision,
        duracion_s=float(duracion),
        rango_mv=float(rango),
        fraccion_no_finita=fraccion_no_finita,
        fraccion_linea_plana=fraccion_plana,
        fraccion_saturacion=fraccion_saturacion,
        razon_potencia_ruido=razon_ruido,
        deriva_linea_base_mv=deriva,
        frecuencia_cardiaca_lpm=fc,
        rr_cv=rr_cv,
        fraccion_rr_fuera_rango=fraccion_rr_fuera,
        fraccion_atipicos_st=fraccion_atipicos,
        errores=errores,
        advertencias=advertencias,
    )
