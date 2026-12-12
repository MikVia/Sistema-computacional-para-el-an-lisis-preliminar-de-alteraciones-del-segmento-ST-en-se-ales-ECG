"""Pipeline WFDB: lectura, selección de canal, detección R, análisis ST y exportación."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json
import numpy as np
import matplotlib.pyplot as plt
import wfdb
from codigo_02_qrs_deteccion_v2 import detectar_picos_r
from codigo_03_segmento_st_v2 import ConfiguracionST, analizar_segmento_st

UNIDADES_A_MV = {"mv": 1.0, "uv": 0.001, "µv": 0.001, "μv": 0.001, "v": 1000.0}

@dataclass
class RegistroWFDB:
    record_name: str
    canal_indice: int
    canal_nombre: str
    unidad_original: str
    frecuencia_muestreo_hz: float
    senal_mv: np.ndarray

@dataclass
class ResultadoPipeline:
    record_name: str
    canal_indice: int
    canal_nombre: str
    unidad: str
    frecuencia_muestreo_hz: float
    muestras: int
    duracion_s: float
    picos_r: int
    frecuencia_cardiaca_lpm: float
    st_media_mv: float
    st_mediana_mv: float
    st_desviacion_estandar_mv: float
    latidos_st_validos: int
    latidos_st_rechazados: int
    clasificacion: str
    metodo_r: str

def normalizar_unidad_a_mv(senal: np.ndarray, unidad: str) -> tuple[np.ndarray, str]:
    clave = (unidad or "").strip().lower()
    if clave not in UNIDADES_A_MV:
        raise ValueError(f"Unidad no compatible: {unidad!r}. Se esperaban mV, uV/µV o V.")
    return np.asarray(senal, dtype=float) * UNIDADES_A_MV[clave], "mV"

def seleccionar_canal(nombres: list[str], canal_preferido: Optional[str] = None) -> int:
    if not nombres:
        raise ValueError("El registro no contiene nombres de canales.")
    normalizados = [str(n).strip().upper() for n in nombres]
    if canal_preferido is not None:
        preferido = canal_preferido.strip().upper()
        if preferido not in normalizados:
            raise ValueError(f"El canal {canal_preferido!r} no existe. Disponibles: {nombres}")
        return normalizados.index(preferido)
    for candidato in ("MLII", "II", "V5", "V2"):
        if candidato in normalizados:
            return normalizados.index(candidato)
    return 0

def leer_registro_wfdb(ruta_registro: str | Path, canal_preferido: Optional[str] = None) -> RegistroWFDB:
    record = wfdb.rdrecord(str(Path(ruta_registro)), physical=True)
    if record.p_signal is None or record.p_signal.ndim != 2:
        raise RuntimeError("WFDB no devolvió una matriz física canal por canal.")
    nombres = list(record.sig_name or [])
    unidades = list(record.units or [])
    if len(nombres) != record.p_signal.shape[1]:
        nombres = [f"canal_{i}" for i in range(record.p_signal.shape[1])]
    if len(unidades) != record.p_signal.shape[1]:
        raise ValueError("Faltan unidades para uno o más canales.")
    indice = seleccionar_canal(nombres, canal_preferido)
    senal_mv, _ = normalizar_unidad_a_mv(record.p_signal[:, indice], unidades[indice])
    if not np.all(np.isfinite(senal_mv)):
        raise ValueError("El canal contiene NaN o infinitos.")
    return RegistroWFDB(record.record_name, indice, nombres[indice], unidades[indice], float(record.fs), senal_mv)

def ejecutar_pipeline(
    ruta_registro: str | Path,
    canal_preferido: Optional[str] = None,
    configuracion_st: Optional[ConfiguracionST] = None,
    metodo_r: str = "neurokit",
) -> tuple[ResultadoPipeline, np.ndarray, np.ndarray, np.ndarray]:
    registro = leer_registro_wfdb(ruta_registro, canal_preferido)
    fs = int(round(registro.frecuencia_muestreo_hz))
    resultado_r = detectar_picos_r(registro.senal_mv, fs=fs, metodo_deteccion=metodo_r, metodo_limpieza="neurokit")
    resultado_st = analizar_segmento_st(resultado_r.senal_limpia, resultado_r.picos_r, fs=fs, configuracion=configuracion_st)
    resumen = ResultadoPipeline(
        record_name=registro.record_name,
        canal_indice=registro.canal_indice,
        canal_nombre=registro.canal_nombre,
        unidad="mV",
        frecuencia_muestreo_hz=registro.frecuencia_muestreo_hz,
        muestras=len(registro.senal_mv),
        duracion_s=len(registro.senal_mv) / registro.frecuencia_muestreo_hz,
        picos_r=len(resultado_r.picos_r),
        frecuencia_cardiaca_lpm=resultado_r.frecuencia_cardiaca_lpm,
        st_media_mv=resultado_st.desviacion_media_mv,
        st_mediana_mv=resultado_st.desviacion_mediana_mv,
        st_desviacion_estandar_mv=resultado_st.desviacion_estandar_mv,
        latidos_st_validos=len(resultado_st.picos_validos),
        latidos_st_rechazados=len(resultado_st.picos_rechazados),
        clasificacion=resultado_st.clasificacion,
        metodo_r=resultado_r.metodo,
    )
    return resumen, registro.senal_mv, resultado_r.senal_limpia, resultado_r.picos_r

def guardar_resultado_json(resultado: ResultadoPipeline, ruta_salida: str | Path) -> Path:
    ruta = Path(ruta_salida)
    ruta.write_text(json.dumps(asdict(resultado), ensure_ascii=False, indent=2), encoding="utf-8")
    return ruta

def graficar_resultado(senal_original, senal_limpia, picos_r, resultado, ruta_salida, segundos_mostrar=10.0) -> Path:
    fs = resultado.frecuencia_muestreo_hz
    n = min(len(senal_limpia), int(segundos_mostrar * fs))
    t = np.arange(n) / fs
    visibles = picos_r[picos_r < n]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(t, senal_original[:n], linewidth=0.7, alpha=0.45, label="ECG original")
    ax.plot(t, senal_limpia[:n], linewidth=1.0, label="ECG limpio")
    ax.scatter(visibles / fs, senal_limpia[visibles], s=24, label="Picos R", zorder=3)
    ax.set_title(f"{resultado.record_name} | {resultado.canal_nombre} | {resultado.frecuencia_cardiaca_lpm:.1f} lpm | {resultado.clasificacion} ({resultado.st_mediana_mv:+.3f} mV)")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Amplitud (mV)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()
    ruta = Path(ruta_salida)
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return ruta
