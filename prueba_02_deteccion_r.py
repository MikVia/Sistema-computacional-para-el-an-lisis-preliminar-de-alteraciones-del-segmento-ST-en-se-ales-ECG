"""
prueba_02_deteccion_r.py

Pruebas básicas e intermedias para la detección de picos R.
"""

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ_PROYECTO / "resultados"
DATOS_GENERADOS_DIR = RAIZ_PROYECTO / "datos_prueba_generados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
DATOS_GENERADOS_DIR.mkdir(parents=True, exist_ok=True)

import neurokit2 as nk
import numpy as np

from codigo_02_qrs_deteccion_v2 import (
    detectar_picos_r,
    graficar_deteccion,
)


def crear_senal(
    duracion: int,
    fs: int,
    fc: int,
    ruido: float,
    semilla: int,
) -> np.ndarray:
    return np.asarray(
        nk.ecg_simulate(
            duration=duracion,
            sampling_rate=fs,
            heart_rate=fc,
            noise=ruido,
            random_state=semilla,
        ),
        dtype=float,
    )


def comprobar_resultado(
    resultado,
    duracion: float,
    fc_objetivo: float,
    tolerancia_fc: float,
) -> None:
    esperados = duracion * fc_objetivo / 60.0
    diferencia_conteo = abs(len(resultado.picos_r) - esperados)

    assert len(resultado.picos_r) >= 2, "Se detectaron menos de dos picos R."
    assert diferencia_conteo <= 2, (
        f"El conteo se alejó demasiado: esperados≈{esperados:.1f}, "
        f"detectados={len(resultado.picos_r)}."
    )
    assert abs(resultado.frecuencia_cardiaca_lpm - fc_objetivo) <= tolerancia_fc, (
        f"FC esperada={fc_objetivo}, "
        f"FC calculada={resultado.frecuencia_cardiaca_lpm:.2f}."
    )
    assert np.all(np.diff(resultado.picos_r) > 0), (
        "Los picos R no están ordenados."
    )
    assert np.all(resultado.intervalos_rr_s >= 0.25), (
        "Se detectaron intervalos RR menores que el periodo refractario."
    )
    assert np.all(np.isfinite(resultado.senal_limpia)), (
        "La señal limpia contiene valores no finitos."
    )


def ejecutar_pruebas() -> None:
    fs = 500
    duracion = 20
    fc = 72

    # Prueba 1: señal relativamente limpia.
    limpia = crear_senal(
        duracion=duracion,
        fs=fs,
        fc=fc,
        ruido=0.01,
        semilla=10,
    )
    resultado_limpio = detectar_picos_r(
        limpia,
        fs=fs,
        metodo_deteccion="neurokit",
    )
    comprobar_resultado(
        resultado_limpio,
        duracion=duracion,
        fc_objetivo=fc,
        tolerancia_fc=3.0,
    )

    # Prueba 2: señal con más ruido.
    ruidosa = crear_senal(
        duracion=duracion,
        fs=fs,
        fc=fc,
        ruido=0.12,
        semilla=11,
    )
    resultado_ruidoso = detectar_picos_r(
        ruidosa,
        fs=fs,
        metodo_deteccion="neurokit",
    )
    comprobar_resultado(
        resultado_ruidoso,
        duracion=duracion,
        fc_objetivo=fc,
        tolerancia_fc=6.0,
    )

    # Prueba 3: rechazo de una señal constante.
    try:
        detectar_picos_r(np.zeros(fs * 5), fs=fs)
    except ValueError:
        pass
    else:
        raise AssertionError("No se rechazó una señal constante.")

    # Prueba 4: rechazo de una señal demasiado corta.
    try:
        detectar_picos_r(np.ones(fs), fs=fs)
    except ValueError:
        pass
    else:
        raise AssertionError("No se rechazó una señal menor de 2 segundos.")

    # Prueba 5: generar gráficas separadas.
    salida_limpia = RESULTADOS_DIR / "resultado_prueba_02_limpia.png"
    salida_ruido = RESULTADOS_DIR / "resultado_prueba_02_ruidosa.png"

    graficar_deteccion(
        limpia,
        resultado_limpio,
        fs=fs,
        ruta_salida=salida_limpia,
        titulo="Picos R - señal limpia",
        mostrar=False,
    )
    graficar_deteccion(
        ruidosa,
        resultado_ruidoso,
        fs=fs,
        ruta_salida=salida_ruido,
        titulo="Picos R - señal con ruido",
        mostrar=False,
    )

    assert salida_limpia.exists() and salida_limpia.stat().st_size > 0
    assert salida_ruido.exists() and salida_ruido.stat().st_size > 0

    print("PRUEBAS DE DETECCIÓN R SUPERADAS")
    print(
        f"Señal limpia: {len(resultado_limpio.picos_r)} picos, "
        f"{resultado_limpio.frecuencia_cardiaca_lpm:.2f} lpm"
    )
    print(
        f"Señal ruidosa: {len(resultado_ruidoso.picos_r)} picos, "
        f"{resultado_ruidoso.frecuencia_cardiaca_lpm:.2f} lpm"
    )
    print(f"Gráfica limpia: {salida_limpia}")
    print(f"Gráfica ruidosa: {salida_ruido}")


if __name__ == "__main__":
    ejecutar_pruebas()
