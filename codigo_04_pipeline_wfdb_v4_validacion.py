"""
codigo_04_pipeline_wfdb_v4_validacion.py

Pipeline WFDB con control de calidad previo a la clasificación.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional
import json

import numpy as np

from codigo_02_qrs_deteccion_v2 import detectar_picos_r
from codigo_03_segmento_st_v3 import ConfiguracionST, analizar_segmento_st
from codigo_04_pipeline_wfdb_v2 import leer_registro_wfdb
from codigo_05_calidad_senal import (
    ConfiguracionCalidad,
    ResultadoCalidad,
    evaluar_calidad_senal,
)


@dataclass
class ResultadoPipelineCalidad:
    record_name: str
    canal_nombre: str
    unidad: str
    frecuencia_muestreo_hz: float
    duracion_s: float

    nivel_calidad: str
    puntaje_calidad: int
    requiere_revision: bool
    errores_calidad: list[str]
    advertencias_calidad: list[str]

    picos_r: int
    frecuencia_cardiaca_lpm: Optional[float]
    st_mediana_mv: Optional[float]
    st_desviacion_estandar_mv: Optional[float]
    latidos_st_validos: int
    latidos_st_rechazados: int
    clasificacion: str


def ejecutar_pipeline_con_calidad(
    ruta_registro: str | Path,
    canal_preferido: Optional[str] = None,
    configuracion_st: Optional[ConfiguracionST] = None,
    configuracion_calidad: Optional[ConfiguracionCalidad] = None,
) -> tuple[ResultadoPipelineCalidad, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Ejecuta el análisis y bloquea la clasificación cuando la señal
    se considera no utilizable.
    """
    registro = leer_registro_wfdb(ruta_registro, canal_preferido)
    fs = int(round(registro.frecuencia_muestreo_hz))

    calidad_inicial = evaluar_calidad_senal(
        registro.senal_mv,
        fs=fs,
        configuracion=configuracion_calidad,
    )

    if not calidad_inicial.utilizable:
        resultado = ResultadoPipelineCalidad(
            record_name=registro.record_name,
            canal_nombre=registro.canal_nombre,
            unidad="mV",
            frecuencia_muestreo_hz=registro.frecuencia_muestreo_hz,
            duracion_s=len(registro.senal_mv) / registro.frecuencia_muestreo_hz,
            nivel_calidad=calidad_inicial.nivel,
            puntaje_calidad=calidad_inicial.puntaje,
            requiere_revision=True,
            errores_calidad=calidad_inicial.errores,
            advertencias_calidad=calidad_inicial.advertencias,
            picos_r=0,
            frecuencia_cardiaca_lpm=None,
            st_mediana_mv=None,
            st_desviacion_estandar_mv=None,
            latidos_st_validos=0,
            latidos_st_rechazados=0,
            clasificacion="No evaluable",
        )
        return resultado, registro.senal_mv, None, np.array([], dtype=int)

    resultado_r = detectar_picos_r(
        registro.senal_mv,
        fs=fs,
        metodo_deteccion="neurokit",
        metodo_limpieza="neurokit",
    )

    calidad_rr = evaluar_calidad_senal(
        registro.senal_mv,
        fs=fs,
        picos_r=resultado_r.picos_r,
        configuracion=configuracion_calidad,
    )

    if not calidad_rr.utilizable:
        resultado = ResultadoPipelineCalidad(
            record_name=registro.record_name,
            canal_nombre=registro.canal_nombre,
            unidad="mV",
            frecuencia_muestreo_hz=registro.frecuencia_muestreo_hz,
            duracion_s=len(registro.senal_mv) / registro.frecuencia_muestreo_hz,
            nivel_calidad=calidad_rr.nivel,
            puntaje_calidad=calidad_rr.puntaje,
            requiere_revision=True,
            errores_calidad=calidad_rr.errores,
            advertencias_calidad=calidad_rr.advertencias,
            picos_r=len(resultado_r.picos_r),
            frecuencia_cardiaca_lpm=resultado_r.frecuencia_cardiaca_lpm,
            st_mediana_mv=None,
            st_desviacion_estandar_mv=None,
            latidos_st_validos=0,
            latidos_st_rechazados=0,
            clasificacion="No evaluable",
        )
        return (
            resultado,
            registro.senal_mv,
            resultado_r.senal_limpia,
            resultado_r.picos_r,
        )

    resultado_st = analizar_segmento_st(
        resultado_r.senal_limpia,
        resultado_r.picos_r,
        fs=fs,
        configuracion=configuracion_st,
    )

    calidad_final = evaluar_calidad_senal(
        registro.senal_mv,
        fs=fs,
        picos_r=resultado_r.picos_r,
        desviaciones_st_mv=resultado_st.desviaciones_mv,
        configuracion=configuracion_calidad,
    )

    clasificacion = (
        resultado_st.clasificacion
        if calidad_final.utilizable
        else "No evaluable"
    )

    resultado = ResultadoPipelineCalidad(
        record_name=registro.record_name,
        canal_nombre=registro.canal_nombre,
        unidad="mV",
        frecuencia_muestreo_hz=registro.frecuencia_muestreo_hz,
        duracion_s=len(registro.senal_mv) / registro.frecuencia_muestreo_hz,
        nivel_calidad=calidad_final.nivel,
        puntaje_calidad=calidad_final.puntaje,
        requiere_revision=calidad_final.requiere_revision,
        errores_calidad=calidad_final.errores,
        advertencias_calidad=calidad_final.advertencias,
        picos_r=len(resultado_r.picos_r),
        frecuencia_cardiaca_lpm=resultado_r.frecuencia_cardiaca_lpm,
        st_mediana_mv=resultado_st.desviacion_mediana_mv,
        st_desviacion_estandar_mv=resultado_st.desviacion_estandar_mv,
        latidos_st_validos=len(resultado_st.picos_validos),
        latidos_st_rechazados=len(resultado_st.picos_rechazados),
        clasificacion=clasificacion,
    )

    return (
        resultado,
        registro.senal_mv,
        resultado_r.senal_limpia,
        resultado_r.picos_r,
    )


def guardar_resultado_calidad_json(
    resultado: ResultadoPipelineCalidad,
    ruta_salida: str | Path,
) -> Path:
    ruta = Path(ruta_salida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(asdict(resultado), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ruta
