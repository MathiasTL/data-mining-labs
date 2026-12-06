# Corrección de la ventana del calibrador de LightGBM v2

Corrección posterior a la evaluación v2. Usa las predicciones congeladas de LightGBM P3 (semanas 60 a 91): no reentrena el modelo ni cambia los umbrales ni el resultado histórico de `v2-run1`.

- `development_diagnostics.csv`: calibración de la isotónica oficial en desarrollo. Medida en conjunto (60 a 73), la razón predicho/observado es 1,000; por bloques es 0,83 (60 a 63), 1,26 (64 a 65) y 1,52 (66 a 73).
- `window_selection.csv`: backtest solo con desarrollo. Para cada semana de la 68 a la 73 se ajusta la isotónica con las *n* semanas anteriores. Desvío agrupado: 1,6 % con 4 semanas, 3,7 % con 6 y 22,3 % con 8. Se elige 4.
- `oot_comparison.csv`: aplicación única al OOT. Isotónica 60 a 73: razón 1,62, ECE 0,0136, no cumple. Isotónica 70 a 73: razón 1,08, ECE 0,0020, Brier 0,02093 frente a 0,02141 de referencia, **cumple** los tres criterios del protocolo. AUC 0,751 en ambos.
- `manifest.json`: hash de las predicciones de entrada, ventanas probadas, ventana elegida y semanas de ajuste.

La referencia del Brier es el pronóstico constante igual a la tasa de las semanas con que se ajustó cada calibrador. La selección rechaza cualquier semana ≥ 74 y un test (`tests/test_calibration_window.py`) comprueba que no cambia al alterar las etiquetas del OOT.

**Límite:** la corrección se diseñó después de consultar el OOT. Su selección no usa el OOT, pero la revisión surgió de su resultado, y no hay un periodo intacto para validarla.

## Reproducción

Con las predicciones generadas según el [README de explicaciones](../explanations-v2/README.md), elegir un directorio de salida nuevo:

```sh
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.calibration_window \
  results/modeling/explanations-v2/predictions.parquet results/modeling/v2-recal-nueva \
  --artifact .venv/lightgbm-v2-bundle --artifact-out .venv/lightgbm-v2-recal-bundle-nuevo
```

La ejecución registrada usó las predicciones de una reconstrucción con los mismos SHA-256 de matrices que la corrida oficial y con `submission.csv` idéntico byte a byte.
