# Explicaciones del LightGBM v2 reconstruido

Análisis posterior de la selección congelada de `v2-run1`. No se repitió la selección ni se modificó el resultado histórico. Los SHA-256 de train y OOT son idénticos a los registrados en `final.done`. La nueva lectura del OOT, ya conocido, quedó registrada en `oot_explanatory_read.json`; no constituye una evaluación independiente.

- `shap_local.csv`: cinco solicitudes por periodo, elegidas por posiciones del ranking de riesgo crudo sin usar la etiqueta; contiene las contribuciones de todas las características.
- `shap_rank.csv` y `shap_period_comparison.csv`: ranking global con muestra de hasta 20 000 casos, semilla 42, y comparación de P3-ajuste/P3-validación con OOT.
- `historical_fidelity.csv`: las 16 comparaciones agregadas coinciden con la corrida histórica a tolerancia absoluta de `1e-8`. No demuestra identidad de predicciones históricas caso a caso.
- `submission.csv`: score crudo, idéntico byte a byte al CSV oficial del prototipo. `test_predictions.csv` separa las salidas cruda y calibrada. Los diez casos sin etiqueta solo verifican compatibilidad.

En el caso OOT `1884178`, el score crudo fue `0,02427`. `person_2__n_records` aportó `+0,3501` y `credit_bureau_a_1__n_records` aportó `−0,1967` al margen. Son contribuciones en log-odds, no puntos porcentuales ni efectos causales. La probabilidad calibrada se registra como diagnóstico: el incumplimiento del criterio de calibración OOT sigue vigente.

## Reproducción

Usar las matrices E5-v2 producidas por la [preparación oficial](../../../development/03-preparacion-datos.md), o una copia con los mismos hashes. Elegir directorios nuevos para no sobrescribir la evidencia.

```sh
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.export_selected \
  --matrix-dir data/artifacts/preparation/E5-v2 \
  --reference results/modeling/v2-run1 \
  --artifact-dir .venv/lightgbm-v2-bundle-nuevo \
  --report-dir results/modeling/explanations-v2-nueva
```

El bundle de esta ejecución está localmente en `.venv/lightgbm-v2-bundle` (no versionado; conservar una copia si se recrea el entorno). Puede cargarse con `dm_credit.modeling.artifact.load_artifact` y usarse mediante `.predict(frame)` sobre características E5, sin `target` ni reentrenamiento. El código comprueba los hashes del bundle y verifica que la predicción y la calibración sean iguales antes y después de persistir.
