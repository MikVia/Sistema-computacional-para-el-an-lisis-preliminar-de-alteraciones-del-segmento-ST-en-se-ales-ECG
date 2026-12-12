from __future__ import annotations
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ_PROYECTO / "resultados"
DATOS_GENERADOS_DIR = RAIZ_PROYECTO / "datos_prueba_generados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
DATOS_GENERADOS_DIR.mkdir(parents=True, exist_ok=True)
import csv, json, shutil
import numpy as np
import wfdb
from codigo_03_segmento_st_v3 import ConfiguracionST
from codigo_04_pipeline_wfdb_v2 import ejecutar_pipeline, graficar_resultado, guardar_resultado_json

BASE = DATOS_GENERADOS_DIR / "registros_wfdb_prueba"

def crear_senal_controlada(desviacion_st_mv, fs=500, duracion_s=20, fc_lpm=60, ruido_mv=0.002, semilla=42):
    rng = np.random.default_rng(semilla)
    n = fs * duracion_s
    x = rng.normal(0.0, ruido_mv, n)
    picos = np.asarray(np.round(np.arange(1.0, duracion_s - 0.5, 60.0/fc_lpm) * fs), dtype=int)
    for r in picos:
        for centro, amp, sigma_s in [
            (r-int(0.18*fs), 0.10, 0.025),
            (r-int(0.025*fs), -0.15, 0.008),
            (r, 1.00, 0.010),
            (r+int(0.028*fs), -0.22, 0.010),
            (r+int(0.24*fs), 0.20, 0.045),
        ]:
            sigma = max(1, int(sigma_s*fs))
            idx = np.arange(max(0, centro-4*sigma), min(n, centro+4*sigma))
            x[idx] += amp*np.exp(-0.5*((idx-centro)/sigma)**2)
        x[r+int(round(0.08*fs)):r+int(round(0.12*fs))] += desviacion_st_mv
    return x

def guardar_wfdb(nombre, senal_ii, fs=500):
    BASE.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(senal_ii))/fs
    resp = 0.05*np.sin(2*np.pi*0.25*t)
    wfdb.wrsamp(record_name=nombre, fs=fs, units=['mV','mV'], sig_name=['RESP','II'], p_signal=np.column_stack([resp, senal_ii]), fmt=['16','16'], write_dir=str(BASE))
    return BASE/nombre

def ejecutar_caso(nombre, st, clase, semilla):
    ruta = guardar_wfdb(nombre, crear_senal_controlada(st, semilla=semilla))
    cfg = ConfiguracionST(referencia_inicio_ms=-120, referencia_fin_ms=-80, st_inicio_ms=80, st_fin_ms=120, umbral_depresion_mv=-0.05, umbral_elevacion_mv=0.10, max_desviacion_absoluta_mv=1.0)
    resultado, original, limpia, picos = ejecutar_pipeline(ruta, configuracion_st=cfg)
    assert resultado.canal_nombre == 'II'
    assert abs(resultado.frecuencia_cardiaca_lpm-60.0) <= 3.0
    assert resultado.clasificacion == clase
    assert abs(resultado.st_mediana_mv-st) <= 0.025
    assert resultado.picos_r >= 17
    j = RESULTADOS_DIR / f"resultado_prueba_04_{nombre}.json"
    g = RESULTADOS_DIR / f"resultado_prueba_04_{nombre}.png"
    guardar_resultado_json(resultado, j)
    graficar_resultado(original, limpia, picos, resultado, g)
    contenido = json.loads(j.read_text(encoding='utf-8'))
    assert contenido['canal_nombre'] == 'II' and contenido['clasificacion'] == clase
    return {'registro':nombre,'canal':resultado.canal_nombre,'fc_lpm':round(resultado.frecuencia_cardiaca_lpm,3),'st_mediana_mv':round(resultado.st_mediana_mv,5),'clasificacion':resultado.clasificacion,'picos_r':resultado.picos_r,'latidos_st_validos':resultado.latidos_st_validos,'latidos_st_rechazados':resultado.latidos_st_rechazados,'json':str(j),'grafica':str(g)}

def main():
    if BASE.exists(): shutil.rmtree(BASE)
    filas = [
        ejecutar_caso('wfdb_normal',0.00,'Normal',201),
        ejecutar_caso('wfdb_depresion',-0.08,'Depresión ST',202),
        ejecutar_caso('wfdb_elevacion',0.15,'Elevación ST',203),
    ]
    try:
        ejecutar_pipeline(BASE/'wfdb_normal', canal_preferido='V9')
    except ValueError:
        pass
    else:
        raise AssertionError('No se rechazó un canal inexistente.')
    csv_path = RESULTADOS_DIR / "resultado_prueba_04_resumen.csv"
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=filas[0].keys()); w.writeheader(); w.writerows(filas)
    print('PRUEBAS DEL PIPELINE WFDB SUPERADAS')
    for x in filas:
        print(f"{x['registro']}: canal={x['canal']}, FC={x['fc_lpm']:.2f} lpm, ST={x['st_mediana_mv']:+.3f} mV, clase={x['clasificacion']}")
    print(f'Resumen: {csv_path}')

if __name__ == '__main__': main()
