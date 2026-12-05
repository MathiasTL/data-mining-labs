# v2.1 candidata: recalibración semanal retrospectiva

Se conserva LightGBM P3 y el score crudo. Para cada semana `t` entre 74 y 91 se ajusta un intercepto de log-odds con las cuatro semanas de solicitud `t−d−4` a `t−d−1`, donde `d` vale 0, 2 o 4 semanas adicionales de retraso simulado. Se compara con el score crudo, la isotónica oficial fija y un pronóstico constante por semana igual a la tasa de la misma ventana de ajuste.

| Método | Retraso adicional | ECE agrupado | Desvío relativo agrupado | Brier agrupado | Semanas que cumplen |
|---|---:|---:|---:|---:|---:|
| Isotónica original | — | 0,01359 | 62,09 % | 0,02113 | — |
| Intercepto móvil | 0 | 0,00127 | 0,70 % | 0,02085 | 16/18 |
| Intercepto móvil | 2 | 0,00131 | 2,31 % | 0,02085 | 15/18 |
| Intercepto móvil | 4 | 0,00140 | 3,80 % | 0,02085 | 14/18 |

Los tres escenarios mejoran ECE, Brier y log loss frente a la isotónica y al crudo. Cumplen globalmente ECE < 0,01, desvío < 20 % y Brier inferior al pronóstico constante correspondiente, pero **no en todas las semanas**. El intercepto común no invierte el orden dentro de una semana; al cambiar entre semanas, el orden agrupado puede variar. El AUC agrupado de la candidata quedó entre 0,75179 y 0,75219, frente a 0,75184 del score crudo.

**Límite:** es una simulación sobre OOT conocido. Parte de sus etiquetas se usa retrospectivamente para actualizar semanas posteriores, nunca la semana evaluada ni semanas futuras. El `target` no tiene fecha verificada de disponibilidad; los retrasos son supuestos, no una garantía operativa. No se eligió un retraso óptimo ni se publicó un calibrador operativo; el prototipo y la evaluación oficial no cambian.

[Resultados agrupados](rolling_summary.csv) · [resultados semanales y límites de ajuste](rolling_weekly.csv).

```sh
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.rolling_recalibration \
  results/modeling/explanations-v2/predictions.parquet results/modeling/explanations-v2
```
