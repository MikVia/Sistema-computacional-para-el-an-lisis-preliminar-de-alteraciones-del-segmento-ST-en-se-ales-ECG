"""
ejecutar_todas_las_pruebas.py

Ejecuta las pruebas 1 a 6 en un mismo proceso y genera un reporte
JSON, CSV, HTML, LOG y una gráfica de tiempos.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import csv
import gc
import html
import importlib
import io
import json
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_ecg_runner_unico")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

RESULTADOS_DIR = BASE / "resultados"
RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
SALIDA_JSON = RESULTADOS_DIR / "resultado_prueba_07_resumen.json"
SALIDA_CSV = RESULTADOS_DIR / "resultado_prueba_07_resumen.csv"
SALIDA_HTML = RESULTADOS_DIR / "reporte_pruebas_ecg.html"
SALIDA_LOG = RESULTADOS_DIR / "resultado_prueba_07_log.txt"
SALIDA_GRAFICA = RESULTADOS_DIR / "resultado_prueba_07_tiempos.png"

PRUEBAS = [
    ("Prueba 1", "Simulación ECG", "prueba_01_simulacion", "ejecutar_pruebas"),
    ("Prueba 2", "Detección de picos R", "prueba_02_deteccion_r", "ejecutar_pruebas"),
    ("Prueba 3", "Medición del segmento ST", "prueba_03_segmento_st", "ejecutar_pruebas"),
    ("Prueba 4", "Pipeline completo WFDB", "prueba_04_pipeline_wfdb", "main"),
    ("Prueba 5", "Control de calidad", "prueba_05_calidad_senal", "ejecutar_pruebas"),
    ("Prueba 6", "Validación controlada", "prueba_06_validacion_referencias", "ejecutar_validacion"),
]


@dataclass
class ResultadoPrueba:
    numero: str
    nombre: str
    modulo: str
    funcion: str
    estado: str
    duracion_s: float
    salida_estandar: str
    salida_error: str


def ejecutar_prueba(numero: str, nombre: str, modulo: str, funcion: str) -> ResultadoPrueba:
    salida = io.StringIO()
    errores = io.StringIO()
    inicio = time.perf_counter()
    estado = "SUPERADA"

    try:
        with redirect_stdout(salida), redirect_stderr(errores):
            mod = importlib.import_module(modulo)
            callable_prueba = getattr(mod, funcion)
            callable_prueba()
    except Exception as exc:
        estado = "FALLIDA"
        import traceback
        traceback.print_exc(file=errores)
    finally:
        plt.close("all")
        gc.collect()

    duracion = time.perf_counter() - inicio

    return ResultadoPrueba(
        numero=numero,
        nombre=nombre,
        modulo=modulo,
        funcion=funcion,
        estado=estado,
        duracion_s=round(duracion, 3),
        salida_estandar=salida.getvalue().strip(),
        salida_error=errores.getvalue().strip(),
    )


def guardar_resultados(resultados: list[ResultadoPrueba]) -> None:
    total = len(resultados)
    superadas = sum(r.estado == "SUPERADA" for r in resultados)
    fallidas = total - superadas
    duracion_total = round(sum(r.duracion_s for r in resultados), 3)

    resumen = {
        "total": total,
        "superadas": superadas,
        "fallidas": fallidas,
        "porcentaje_superado": round(superadas / total * 100, 2) if total else 0,
        "duracion_total_s": duracion_total,
    }

    SALIDA_JSON.write_text(
        json.dumps(
            {"resumen": resumen, "pruebas": [asdict(r) for r in resultados]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    with SALIDA_CSV.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=["numero", "nombre", "modulo", "funcion", "estado", "duracion_s"],
        )
        escritor.writeheader()
        for r in resultados:
            escritor.writerow({
                "numero": r.numero,
                "nombre": r.nombre,
                "modulo": r.modulo,
                "funcion": r.funcion,
                "estado": r.estado,
                "duracion_s": r.duracion_s,
            })

    bloques = []
    for r in resultados:
        bloques.extend([
            "=" * 78,
            f"{r.numero} - {r.nombre} | {r.estado} | {r.duracion_s:.3f} s",
            f"Módulo: {r.modulo} | Función: {r.funcion}",
            "-" * 78,
            "SALIDA ESTÁNDAR:",
            r.salida_estandar or "(sin salida)",
            "",
            "SALIDA DE ERROR:",
            r.salida_error or "(sin errores)",
            "",
        ])
    SALIDA_LOG.write_text("\n".join(bloques), encoding="utf-8")

    nombres = [r.numero for r in resultados]
    tiempos = [r.duracion_s for r in resultados]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    barras = ax.bar(nombres, tiempos)
    ax.set_title("Tiempo de ejecución de las pruebas ECG")
    ax.set_xlabel("Prueba")
    ax.set_ylabel("Tiempo (s)")
    ax.grid(axis="y", alpha=0.25)
    maximo = max(tiempos + [1])
    for barra, valor in zip(barras, tiempos):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height() + maximo * 0.02,
            f"{valor:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, maximo * 1.18)
    fig.tight_layout()
    fig.savefig(SALIDA_GRAFICA, dpi=200, bbox_inches="tight")
    plt.close(fig)

    filas = []
    detalles = []
    for r in resultados:
        clase = "ok" if r.estado == "SUPERADA" else "fail"
        filas.append(f"""
        <tr>
            <td>{html.escape(r.numero)}</td>
            <td>{html.escape(r.nombre)}</td>
            <td><code>{html.escape(r.modulo)}</code></td>
            <td class=\"{clase}\">{html.escape(r.estado)}</td>
            <td>{r.duracion_s:.3f}</td>
        </tr>""")
        detalles.append(f"""
        <details>
            <summary>{html.escape(r.numero)} — {html.escape(r.nombre)}</summary>
            <h4>Salida estándar</h4>
            <pre>{html.escape(r.salida_estandar or '(sin salida)')}</pre>
            <h4>Salida de error</h4>
            <pre>{html.escape(r.salida_error or '(sin errores)')}</pre>
        </details>""")

    documento = f"""<!DOCTYPE html>
<html lang=\"es\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Reporte de pruebas ECG</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 0; background:#f4f6f8; color:#222; }}
.contenedor {{ max-width:1100px; margin:30px auto; background:white; padding:28px; border-radius:12px; box-shadow:0 4px 18px rgba(0,0,0,.08); }}
h1,h2 {{ color:#234b78; }}
.resumen {{ display:grid; grid-template-columns:repeat(4,minmax(140px,1fr)); gap:12px; margin-bottom:24px; }}
.tarjeta {{ border:1px solid #d8dee6; border-radius:10px; padding:16px; background:#fafbfd; }}
.valor {{ font-size:1.8rem; font-weight:bold; margin-top:6px; }}
table {{ border-collapse:collapse; width:100%; margin-bottom:24px; }}
th,td {{ border:1px solid #d7dce2; padding:10px; text-align:left; }}
th {{ background:#eaf1f8; }}
.ok {{ color:#1f7a38; font-weight:bold; }}
.fail {{ color:#b42318; font-weight:bold; }}
pre {{ white-space:pre-wrap; background:#111827; color:#f9fafb; border-radius:8px; padding:14px; overflow-x:auto; }}
details {{ margin-bottom:10px; border:1px solid #d8dee6; border-radius:8px; padding:10px 14px; }}
summary {{ cursor:pointer; font-weight:bold; }}
img {{ max-width:100%; border:1px solid #d8dee6; border-radius:8px; }}
.nota {{ background:#fff8e6; border-left:5px solid #d69e00; padding:12px 14px; margin-top:20px; }}
</style>
</head>
<body>
<div class=\"contenedor\">
<h1>Reporte automático de pruebas del sistema ECG</h1>
<div class=\"resumen\">
<div class=\"tarjeta\"><div>Total</div><div class=\"valor\">{total}</div></div>
<div class=\"tarjeta\"><div>Superadas</div><div class=\"valor\">{superadas}</div></div>
<div class=\"tarjeta\"><div>Fallidas</div><div class=\"valor\">{fallidas}</div></div>
<div class=\"tarjeta\"><div>Tiempo total</div><div class=\"valor\">{duracion_total:.2f} s</div></div>
</div>
<h2>Resumen</h2>
<table><thead><tr><th>Prueba</th><th>Descripción</th><th>Módulo</th><th>Estado</th><th>Tiempo (s)</th></tr></thead>
<tbody>{''.join(filas)}</tbody></table>
<h2>Tiempos de ejecución</h2>
<img src=\"{SALIDA_GRAFICA.name}\" alt=\"Tiempos de ejecución\">
<h2>Salidas detalladas</h2>
{''.join(detalles)}
<div class=\"nota\"><strong>Interpretación:</strong> superar estas pruebas demuestra consistencia del software en escenarios controlados. No representa validación clínica.</div>
</div>
</body>
</html>"""
    SALIDA_HTML.write_text(documento, encoding="utf-8")


def main() -> int:
    resultados = []
    print("EJECUTANDO PRUEBAS DEL SISTEMA ECG")
    print("=" * 72)
    for numero, nombre, modulo, funcion in PRUEBAS:
        print(f"{numero}: {nombre}...", end=" ", flush=True)
        resultado = ejecutar_prueba(numero, nombre, modulo, funcion)
        resultados.append(resultado)
        print(f"{resultado.estado} ({resultado.duracion_s:.3f} s)")

    guardar_resultados(resultados)
    superadas = sum(r.estado == "SUPERADA" for r in resultados)
    print("=" * 72)
    print(f"Pruebas superadas: {superadas}/{len(resultados)}")
    print(f"HTML: {SALIDA_HTML}")
    print(f"JSON: {SALIDA_JSON}")
    print(f"CSV: {SALIDA_CSV}")
    print(f"LOG: {SALIDA_LOG}")
    print(f"Gráfica: {SALIDA_GRAFICA}")
    return 0 if superadas == len(resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
