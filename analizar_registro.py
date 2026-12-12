"""
analizar_registro.py

Uso:
    python analizar_registro.py RUTA_SIN_EXTENSION
    python analizar_registro.py RUTA_SIN_EXTENSION --canal II

Ejemplo:
    python analizar_registro.py datos_prueba/registros_wfdb/wfdb_normal
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json

from codigo_03_segmento_st_v3 import ConfiguracionST
from codigo_04_pipeline_wfdb_v2 import graficar_resultado
from codigo_04_pipeline_wfdb_v4_validacion import (
    ejecutar_pipeline_con_calidad,
)


def crear_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description=(
            "Procesa un registro WFDB, revisa su calidad y calcula una "
            "clasificación preliminar del segmento ST."
        )
    )
    parser.add_argument(
        "registro",
        help="Ruta del registro WFDB sin extensión .hea o .dat.",
    )
    parser.add_argument(
        "--canal",
        default=None,
        help="Nombre del canal, por ejemplo II, MLII o V5.",
    )
    parser.add_argument(
        "--salida",
        default="resultados_usuario",
        help="Carpeta donde se guardarán el JSON y la gráfica.",
    )
    return parser


def main() -> int:
    args = crear_parser().parse_args()
    ruta_registro = Path(args.registro)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    cfg = ConfiguracionST(
        referencia_inicio_ms=-120,
        referencia_fin_ms=-80,
        st_inicio_ms=80,
        st_fin_ms=120,
        umbral_depresion_mv=-0.05,
        umbral_elevacion_mv=0.10,
        max_desviacion_absoluta_mv=1.0,
    )

    resultado, original, limpia, picos = ejecutar_pipeline_con_calidad(
        ruta_registro,
        canal_preferido=args.canal,
        configuracion_st=cfg,
    )

    nombre = resultado.record_name
    json_path = salida / f"{nombre}_resultado.json"
    json_path.write_text(
        json.dumps(asdict(resultado), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    grafica_path = None
    if limpia is not None and len(picos) > 0:
        grafica_path = salida / f"{nombre}_grafica.png"
        graficar_resultado(
            original,
            limpia,
            picos,
            resultado,
            grafica_path,
            segundos_mostrar=10.0,
        )

    print("=" * 62)
    print(f"Registro: {resultado.record_name}")
    print(f"Canal: {resultado.canal_nombre}")
    print(f"Calidad: {resultado.nivel_calidad}")
    print(f"Puntaje de calidad: {resultado.puntaje_calidad}")
    print(f"Clasificación: {resultado.clasificacion}")
    if resultado.frecuencia_cardiaca_lpm is not None:
        print(
            "Frecuencia cardíaca: "
            f"{resultado.frecuencia_cardiaca_lpm:.2f} lpm"
        )
    if resultado.st_mediana_mv is not None:
        print(f"ST mediana: {resultado.st_mediana_mv:+.4f} mV")
    print(f"JSON: {json_path}")
    if grafica_path is not None:
        print(f"Gráfica: {grafica_path}")
    print("=" * 62)
    print(
        "Aviso: el resultado es preliminar y no sustituye "
        "una valoración médica."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
