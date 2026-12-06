# 6. Implementación

El prototipo académico genera un CSV con el puntaje de riesgo de LightGBM para los casos de prueba. Un `score` más alto indica mayor riesgo relativo. La evaluación fuera de tiempo mostró un error de calibración, por lo que el puntaje sirve para ordenar casos en la demostración. [Evaluación de la calibración](05-evaluacion.md#calibración-om1)

## 6.1 Implementación del plan

### Artefactos entregados

| Artefacto               | Ubicación/comando                                                        | Descripción                                                                           | Estado     |
| ----------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | ---------- |
| Pipeline de preparación | [Configuración v2](../configs/preparation-v2.json)                       | Genera las matrices E5 desde los Parquet originales                                   | Verificado |
| Modelo final            | [Selección de la corrida v2](../results/modeling/v2-run1/selection.json) | LightGBM regenerable con 63 hojas, 300 árboles, tasa de aprendizaje 0,05 y semilla 42 | Verificado |
| Predicciones de prueba  | [submission.csv](../results/modeling/inference-v2/submission.csv)        | Diez filas con `case_id` y `score` en el orden de la plantilla                        | Verificado |
| Prototipo demostrativo  | [Módulo de inferencia](../src/dm_credit/modeling/inference.py)           | Ajusta el modelo, transforma la matriz de prueba y valida el CSV                      | Ejecutado  |

### Generación de predicciones

El comando regenera el modelo P3 con las semanas 0 a 59 y aplica a prueba la misma vista de árboles ajustada con ese bloque. Usa el puntaje base de LightGBM, que también se usó para medir discriminación y fijar los umbrales de evaluación. La salida contiene los diez identificadores de la plantilla, sin duplicados ni nulos, con puntajes finitos entre 0,0060 y 0,0593. La muestra de prueba carece de etiquetas y permite verificar la compatibilidad técnica. [Plantilla](../data/sample_submission.csv) · [Protocolo de modelado](04-modelado.md#42-generar-diseño-de-prueba)

### Uso del prototipo

Ejecutar desde la raíz del repositorio con Python 3.11 o posterior y las dependencias del proyecto (`uv sync --locked`). Si faltan las matrices E5-v2, generar primero la preparación desde los datos originales con el comando del [capítulo 3](03-preparacion-datos.md#resultado-de-la-fase).

```sh
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.inference \
  --out results/modeling/inference-v2/submission.csv
```

Por defecto, el comando lee `data/artifacts/preparation/E5-v2/` y `data/sample_submission.csv`. Para usar una preparación guardada en otra ubicación, pasar `--matrix-dir` con el directorio que contiene `feature_matrix__train.parquet`, su manifiesto y `feature_matrix__test.parquet`. Los parámetros y las exclusiones vienen de la corrida `results/modeling/v2-run1`.

### Demostración interactiva

La pantalla local carga el bundle ya entrenado y una matriz E5 de prueba sin etiquetas. Al pulsar el identificador de una solicitud en la lista lateral, calcula el score crudo y las ocho contribuciones SHAP más grandes en magnitud, con un resumen de los factores que más elevaron y redujeron el puntaje. No reentrena ni abre el OOT. El gráfico usa log-odds, no puntos porcentuales.

```sh
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.demo \
  --artifact .venv/lightgbm-v2-bundle \
  --test-matrix data/artifacts/preparation/E5-v2/feature_matrix__test.parquet
```

Abrir `http://127.0.0.1:8000`. Si la matriz está en otra ubicación, indicar su ruta con `--test-matrix`; si falta el bundle local, seguir la [reproducción del artefacto](../results/modeling/explanations-v2/README.md). La pantalla solo escucha en la interfaz local. No acepta solicitudes nuevas ni emite decisiones crediticias. Como muestra el score crudo, sirve igual con el bundle original o con el de calibrador corregido (`.venv/lightgbm-v2-recal-bundle`, ver [capítulo 4](04-modelado.md#reproducción)); ambos tienen el mismo modelo.

## 6.2 Monitoreo y mantenimiento del plan

En un escenario real se propone monitorear:

| Indicador                            | Frecuencia propuesta               | Señal de alerta                                                                              | Acción sugerida                                                                     |
| ------------------------------------ | ---------------------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Gini/AUC por periodo                 | Semanal, con etiquetas disponibles | Descenso sostenido frente a la referencia temporal                                           | Revisar por semana y segmento antes de evaluar un reajuste                          |
| Distribución de variables y puntajes | Semanal                            | Cambio persistente de PSI frente a P3                                                        | Comparar la cobertura de las fuentes y revisar el Gini cuando maduren las etiquetas |
| Porcentaje de faltantes              | Semanal                            | Aumento persistente frente a P3                                                              | Revisar la fuente y el pipeline de preparación                                      |
| Calibración y tasa de eventos        | Semanal, con etiquetas disponibles | Razón predicha/observada por debajo de 0,8 o por encima de 1,25 durante dos semanas seguidas | Investigar el cambio de tasa base y evaluar una recalibración                       |

## 6.3 Elaborar el informe final

El capítulo 5 conserva las tablas de desempeño y calibración. El capítulo 7 registra las conclusiones y las limitaciones del uso del puntaje. [Evaluación](05-evaluacion.md) · [Conclusiones](07-cierre-del-informe.md)

## 6.4 Proyecto de revisión

### Reproducibilidad

- [x] Pipeline ejecutado desde las fuentes documentadas.
- [x] Dependencias y versiones registradas en `uv.lock` y en la configuración de la corrida.
- [x] Semilla y parámetros disponibles en los artefactos de la corrida.
- [x] Modelo y predicciones regenerados con el módulo de inferencia.
- [x] Prototipo probado por al menos un integrante distinto de quien lo construyó.

### Resultado de revisión

El 1 de diciembre de 2026, la reconstrucción v2 pasó 29 controles de preparación. El SHA-256 de la matriz de entrenamiento coincidió con el registrado en `final.done` para la corrida evaluada. Dos ejecuciones de inferencia generaron archivos idénticos. El 5 de diciembre de 2026, otro integrante reprodujo el proceso de principio a fin en otra máquina (Linux, Python 3.12, frente a macOS y Python 3.11 en la corrida original): pasaron las 797 pruebas, la preparación v2 se reconstruyó desde los Parquet originales con los mismos SHA-256 de las matrices de entrenamiento, OOT y prueba, y la inferencia produjo un CSV idéntico byte a byte al versionado.
