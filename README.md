# PROYECTO COMPLETO: ANÁLISIS PRELIMINAR DEL SEGMENTO ST

## 1. Descripción

Este proyecto implementa un prototipo académico para procesar señales ECG,
detectar picos R, calcular una aproximación de la desviación del segmento ST,
evaluar la calidad técnica de la señal y generar una clasificación preliminar:

- Normal
- Depresión ST
- Elevación ST
- No evaluable

El sistema no sustituye una valoración médica y no está validado como
dispositivo clínico.

## 2. Requisitos

- Python 3.10 o superior
- NumPy
- Matplotlib
- NeuroKit2
- WFDB

Instalación:

```bash
python -m pip install -r requirements.txt
```

## 3. Ejecutar todas las pruebas

En Windows:

```text
EJECUTAR_TODAS_LAS_PRUEBAS.bat
```

En una terminal:

```bash
python ejecutar_todas_las_pruebas.py
```

Los reportes se guardan en la carpeta `resultados`.

## 4. Analizar un registro WFDB

La ruta se escribe sin `.hea` ni `.dat`.

```bash
python analizar_registro.py datos_prueba/registros_wfdb/wfdb_normal
```

Seleccionando una derivación:

```bash
python analizar_registro.py MI_REGISTRO --canal II
```

Los archivos se guardan por defecto en `resultados_usuario`.

## 5. Estructura

- `codigo_01_ecg_simulacion_v2.py`: simulación ECG.
- `codigo_02_qrs_deteccion_v2.py`: limpieza y detección R.
- `codigo_03_segmento_st_v3.py`: medición ST final.
- `codigo_04_pipeline_wfdb_v4_validacion.py`: pipeline con calidad.
- `codigo_05_calidad_senal.py`: controles de calidad.
- `codigo_06_validacion.py`: métricas y matriz de confusión.
- `prueba_01` a `prueba_06`: pruebas unitarias e integrales.
- `analizar_registro.py`: programa principal para un archivo WFDB.
- `documentacion`: memoria técnica y diagramas.
- `datos_prueba`: registros WFDB controlados.
- `resultados`: reportes obtenidos.
- `interfaz_demo`: interfaz funcional con ejemplos incluidos.
- `interfaz_original`: interfaz original; requiere sus imágenes HRxxxx.png.

## 6. Pruebas incluidas

1. Simulación de ECG.
2. Detección de picos R.
3. Medición de casos normal, depresión y elevación.
4. Integración con archivos WFDB.
5. Control de calidad de señal.
6. Validación contra etiquetas controladas.
7. Ejecución automática y reporte.

## 7. Resultado de la validación controlada

En la base sintética incluida:

- 28 registros.
- 24 registros evaluables.
- 4 registros no evaluables por calidad.
- 100 % de aciertos en el escenario controlado.
- Cobertura de 85.71 %.

Estas cifras prueban el funcionamiento del software en casos construidos.
No representan sensibilidad, especificidad ni exactitud clínica.

## 8. Parámetros ST actuales

- Referencia pre-R: de -120 ms a -80 ms.
- Ventana ST aproximada: de +80 ms a +120 ms.
- Depresión: mediana ≤ -0.05 mV.
- Elevación: mediana ≥ +0.10 mV.
- Valores intermedios: normal.

La posición post-R es una aproximación y no una detección clínica del punto J.

## 9. Limitaciones

- Analiza una derivación a la vez.
- No integra síntomas, troponina ni antecedentes.
- Usa ventanas temporales fijas.
- Los umbrales deben validarse con bases reales.
- No cuenta con certificación médica.
