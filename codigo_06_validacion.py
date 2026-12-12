"""
codigo_06_validacion.py

Herramientas para comparar las etiquetas del prototipo contra una tabla
de referencia.

Este módulo calcula:
- matriz de confusión,
- exactitud global,
- cobertura,
- exactitud entre registros evaluables,
- precisión, sensibilidad y F1 por clase,
- promedio macro.

Importante:
Las métricas solo tienen el significado de las etiquetas utilizadas.
Una validación con señales sintéticas comprueba el software, pero no
demuestra rendimiento clínico.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
import csv
import json

import matplotlib.pyplot as plt
import numpy as np


CLASES = [
    "Normal",
    "Depresión ST",
    "Elevación ST",
    "No evaluable",
]


@dataclass
class MetricaClase:
    clase: str
    soporte: int
    verdaderos_positivos: int
    falsos_positivos: int
    falsos_negativos: int
    precision: float
    sensibilidad: float
    f1: float


@dataclass
class ResultadoValidacion:
    total: int
    aciertos: int
    exactitud_global: float
    evaluables_referencia: int
    evaluables_predichos: int
    cobertura: float
    exactitud_evaluable: float
    precision_macro: float
    sensibilidad_macro: float
    f1_macro: float
    clases: list[str]
    matriz_confusion: list[list[int]]
    metricas_por_clase: list[MetricaClase]


def leer_referencias_csv(ruta: str | Path) -> list[dict[str, str]]:
    """Lee registro y etiqueta_referencia desde un CSV."""
    ruta = Path(ruta)

    with ruta.open("r", encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))

    requeridos = {"registro", "etiqueta_referencia"}
    if not filas:
        raise ValueError("La tabla de referencias está vacía.")

    if not requeridos.issubset(filas[0].keys()):
        raise ValueError(
            "El CSV debe contener las columnas registro y etiqueta_referencia."
        )

    for fila in filas:
        if fila["etiqueta_referencia"] not in CLASES:
            raise ValueError(
                f"Etiqueta no reconocida: {fila['etiqueta_referencia']!r}."
            )

    return filas


def crear_matriz_confusion(
    referencias: Iterable[str],
    predicciones: Iterable[str],
    clases: list[str] | None = None,
) -> np.ndarray:
    """Construye una matriz: filas=referencia, columnas=predicción."""
    clases = clases or CLASES
    indices = {clase: i for i, clase in enumerate(clases)}
    matriz = np.zeros((len(clases), len(clases)), dtype=int)

    referencias = list(referencias)
    predicciones = list(predicciones)

    if len(referencias) != len(predicciones):
        raise ValueError("Referencias y predicciones tienen distinta longitud.")

    for referencia, prediccion in zip(referencias, predicciones):
        if referencia not in indices:
            raise ValueError(f"Referencia desconocida: {referencia!r}.")
        if prediccion not in indices:
            raise ValueError(f"Predicción desconocida: {prediccion!r}.")

        matriz[indices[referencia], indices[prediccion]] += 1

    return matriz


def _division_segura(numerador: float, denominador: float) -> float:
    return float(numerador / denominador) if denominador else 0.0


def calcular_metricas(
    referencias: Iterable[str],
    predicciones: Iterable[str],
    clases: list[str] | None = None,
) -> ResultadoValidacion:
    """Calcula métricas de clasificación y abstención."""
    clases = clases or CLASES
    referencias = list(referencias)
    predicciones = list(predicciones)

    matriz = crear_matriz_confusion(referencias, predicciones, clases)
    total = len(referencias)
    aciertos = int(np.trace(matriz))
    exactitud_global = _division_segura(aciertos, total)

    evaluables = [c for c in clases if c != "No evaluable"]
    indices = {c: i for i, c in enumerate(clases)}

    evaluables_referencia = sum(r in evaluables for r in referencias)
    evaluables_predichos = sum(p in evaluables for p in predicciones)
    cobertura = _division_segura(evaluables_predichos, total)

    pares_evaluables = [
        (r, p)
        for r, p in zip(referencias, predicciones)
        if r in evaluables and p in evaluables
    ]
    aciertos_evaluables = sum(r == p for r, p in pares_evaluables)
    exactitud_evaluable = _division_segura(
        aciertos_evaluables,
        len(pares_evaluables),
    )

    metricas = []
    for clase in evaluables:
        i = indices[clase]
        tp = int(matriz[i, i])
        fp = int(np.sum(matriz[:, i]) - tp)
        fn = int(np.sum(matriz[i, :]) - tp)
        soporte = int(np.sum(matriz[i, :]))

        precision = _division_segura(tp, tp + fp)
        sensibilidad = _division_segura(tp, tp + fn)
        f1 = _division_segura(
            2 * precision * sensibilidad,
            precision + sensibilidad,
        )

        metricas.append(
            MetricaClase(
                clase=clase,
                soporte=soporte,
                verdaderos_positivos=tp,
                falsos_positivos=fp,
                falsos_negativos=fn,
                precision=precision,
                sensibilidad=sensibilidad,
                f1=f1,
            )
        )

    precision_macro = float(np.mean([m.precision for m in metricas]))
    sensibilidad_macro = float(np.mean([m.sensibilidad for m in metricas]))
    f1_macro = float(np.mean([m.f1 for m in metricas]))

    return ResultadoValidacion(
        total=total,
        aciertos=aciertos,
        exactitud_global=exactitud_global,
        evaluables_referencia=evaluables_referencia,
        evaluables_predichos=evaluables_predichos,
        cobertura=cobertura,
        exactitud_evaluable=exactitud_evaluable,
        precision_macro=precision_macro,
        sensibilidad_macro=sensibilidad_macro,
        f1_macro=f1_macro,
        clases=clases,
        matriz_confusion=matriz.tolist(),
        metricas_por_clase=metricas,
    )


def guardar_metricas_json(
    resultado: ResultadoValidacion,
    ruta_salida: str | Path,
) -> Path:
    """Guarda las métricas en formato JSON."""
    datos = asdict(resultado)
    ruta = Path(ruta_salida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(datos, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ruta


def graficar_matriz_confusion(
    resultado: ResultadoValidacion,
    ruta_salida: str | Path,
) -> Path:
    """Genera una matriz de confusión para el informe."""
    matriz = np.asarray(resultado.matriz_confusion, dtype=int)
    clases_cortas = [
        "Normal",
        "Depresión",
        "Elevación",
        "No evaluable",
    ]

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    imagen = ax.imshow(matriz, interpolation="nearest")
    fig.colorbar(imagen, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(clases_cortas)),
        yticks=np.arange(len(clases_cortas)),
        xticklabels=clases_cortas,
        yticklabels=clases_cortas,
        xlabel="Clasificación del prototipo",
        ylabel="Etiqueta de referencia",
        title="Matriz de confusión de la prueba controlada",
    )
    ax.tick_params(axis="x", rotation=25)

    limite = matriz.max() / 2.0 if matriz.max() else 0.0
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            ax.text(
                j,
                i,
                str(matriz[i, j]),
                ha="center",
                va="center",
                color="white" if matriz[i, j] > limite else "black",
                fontsize=11,
            )

    fig.tight_layout()
    ruta = Path(ruta_salida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return ruta
