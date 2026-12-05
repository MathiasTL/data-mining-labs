# Recalibración temporal exploratoria de LightGBM v2

Se reutilizaron los scores congelados de la reconstrucción de LightGBM P3, sin reentrenar ni cambiar la demo. La corrección suma un intercepto al log-odds del score, ajustado para igualar la tasa media observada en su ventana. No usa las etiquetas de la ventana que evalúa. El recorte preventivo de extremos podría crear empates, pero el AUC observado coincidió con el del score crudo en los tres bloques.

| Evaluación | Ajuste del intercepto | ECE (isotónica → intercepto) | Desvío relativo absoluto (isotónica → intercepto) | Brier (isotónica → intercepto) |
|---|---|---:|---:|---:|
| Semanas 66–69 | 60–65 | 0,01899 → 0,01849 | 82,36 % → 81,51 % | 0,02232 → 0,02242 |
| Semanas 70–73 | 66–69 | 0,01497 → 0,00188 | 67,01 % → 6,08 % | 0,02164 → 0,02129 |
| Semanas 74–91 (OOT conocido) | 66–73 | 0,01359 → 0,00144 | 62,09 % → 6,41 % | 0,02113 → 0,02085 |

La isotónica se reajusta con las semanas 60 hasta el final del bloque de ajuste de cada fila; en OOT coincide con el diseño oficial (60–73). Para el Brier de referencia, se usa el pronóstico constante dado por la tasa observada en ese bloque acumulado, sin etiquetas de evaluación. Este Brier de referencia no es idéntico al del informe histórico; el Brier del intercepto OOT también es inferior al valor histórico de referencia (0,02152).

**Lectura:** el primer bloque muestra que una corrección de nivel no anticipa el cambio; incluso empeora frente al score crudo. Después del cambio, el intercepto reduce el error y cumple los límites de ECE < 0,01 y desvío < 20 %, además de mejorar el Brier. En el OOT conocido predijo 2,33 % frente a 2,19 % observado. Las ventanas se plantearon tras observar el cambio temporal y los calibradores usan etiquetas históricas según semana de solicitud, no una fecha verificada de disponibilidad; esto no demuestra rendimiento en un periodo intacto ni capacidad operativa de detectar o corregir el cambio en tiempo real. No reemplaza el resultado oficial de OM1 ni el calibrador del prototipo.

[Resultados completos y hash de entrada](recalibration.csv). Reproducción desde la raíz, con las predicciones generadas según el [README](README.md):

```sh
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.recalibration_experiment \
  results/modeling/explanations-v2/predictions.parquet \
  results/modeling/explanations-v2/recalibration.csv
```
