"""
prueba_01_simulacion.py

Pruebas básicas para codigo_01_ecg_simulacion_v2.py.
No requiere pytest; se puede ejecutar directamente con Python.
"""

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ_PROYECTO / "resultados"
DATOS_GENERADOS_DIR = RAIZ_PROYECTO / "datos_prueba_generados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
DATOS_GENERADOS_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np

from codigo_01_ecg_simulacion_v2 import (
    graficar_ecg,
    obtener_resumen,
    simular_ecg,
)


def ejecutar_pruebas() -> None:
    fs = 500
    duracion = 8
    fc = 75

    # Prueba 1: longitud correcta.
    senal = simular_ecg(
        duracion=duracion,
        frecuencia_muestreo=fs,
        frecuencia_cardiaca=fc,
        semilla=123,
    )
    assert len(senal) == duracion * fs, (
        f"Se esperaban {duracion * fs} muestras y se obtuvieron {len(senal)}."
    )

    # Prueba 2: todos los valores deben ser finitos.
    assert np.all(np.isfinite(senal)), "La señal contiene NaN o infinitos."

    # Prueba 3: la señal no debe ser constante.
    assert np.std(senal) > 0.01, "La señal tiene variación insuficiente."

    # Prueba 4: misma semilla, mismo resultado.
    senal_repetida = simular_ecg(
        duracion=duracion,
        frecuencia_muestreo=fs,
        frecuencia_cardiaca=fc,
        semilla=123,
    )
    assert np.allclose(senal, senal_repetida), (
        "La simulación no es reproducible con la misma semilla."
    )

    # Prueba 5: una entrada incorrecta debe producir un error claro.
    try:
        simular_ecg(duracion=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("No se rechazó una duración negativa.")

    # Prueba 6: generar una imagen.
    salida = RESULTADOS_DIR / "resultado_prueba_01.png"
    graficar_ecg(
        senal,
        frecuencia_muestreo=fs,
        titulo="Prueba básica de ECG simulado",
        ruta_salida=salida,
        mostrar=False,
    )
    assert salida.exists() and salida.stat().st_size > 0, (
        "No se generó correctamente la gráfica."
    )

    resumen = obtener_resumen(senal, fs)

    print("PRUEBAS BÁSICAS SUPERADAS")
    print(f"Muestras: {resumen['muestras']}")
    print(f"Duración: {resumen['duracion_s']:.2f} s")
    print(f"Media: {resumen['media']:.5f}")
    print(f"Desviación estándar: {resumen['desviacion_estandar']:.5f}")
    print(f"Mínimo: {resumen['minimo']:.5f}")
    print(f"Máximo: {resumen['maximo']:.5f}")
    print(f"Gráfica: {salida}")


if __name__ == "__main__":
    ejecutar_pruebas()
