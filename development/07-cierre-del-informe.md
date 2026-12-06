# 7. Cierre del informe

## Conclusiones

- **LightGBM ordenó mejor el riesgo en las semanas 74 a 91.** Obtuvo un Gini Stability de 0,484 frente a 0,438 de la regresión logística y 0,000 de la referencia constante. Superó a la regresión en las 18 semanas evaluadas. El periodo ya se había explorado durante el segundo avance. [Evaluación temporal](05-evaluacion.md#estabilidad-temporal)
- **La reducción de falsos positivos se observó en la población total.** Con un recall de 80,7 % frente a 81,0 %, LightGBM habría marcado a 7 656 buenos pagadores menos y detectado 13 incumplimientos menos que la regresión. En el segmento sin historial observado, LightGBM marcó a más buenos pagadores con el mismo recall que la regresión. [Comparación operativa](05-evaluacion.md#falsos-positivos-a-igual-detección-om3-y-on2)
- **Los principales factores se mantuvieron entre periodos.** El tipo de ingreso, la edad, el plazo medio y la educación en solicitudes previas, y la cobertura del registro fiscal C encabezan las contribuciones globales medidas con SHAP. Las explicaciones por caso se calcularon para cinco solicitudes por periodo y se muestran en la demostración interactiva. [Interpretación](05-evaluacion.md#interpretación-om2)
- **La calibración falló con el diseño original y se corrigió después.** Con la isotónica ajustada en las semanas 60 a 73, la tasa media predicha fue 1,62 veces la observada en el periodo fuera de tiempo. La causa fue el cambio de tasa de la semana 66, que la alerta de calibración ubicó. Calibrando con las últimas 4 semanas antes del corte, una regla elegida solo con desarrollo, la razón bajó a 1,08 y se cumplieron los criterios. La corrección se hizo después de consultar el OOT y falta validarla en un periodo nuevo. [Calibración](05-evaluacion.md#calibración-om1) · [Cumplimiento de objetivos](05-evaluacion.md#cumplimiento-de-objetivos)

## Recomendaciones

Usar LightGBM para demostrar la priorización de solicitudes por riesgo. Para interpretar sus salidas como probabilidades de incumplimiento, usar el calibrador corregido, validarlo con etiquetas de un periodo posterior y recalibrar periódicamente con la misma regla de ventana. [Prototipo y monitoreo](06-implementacion.md)

## Lecciones aprendidas

- **La calibración debe revisarse por periodo, no solo en conjunto.** En desarrollo, la isotónica parecía perfecta (razón 1,000) porque los periodos antes y después del cambio de tasa se compensaban; por bloques ya sobreestimaba un 52 %. Un desglose semanal antes de consultar el OOT habría anticipado el problema.

<!-- Completar con aprendizajes reales del equipo sobre: CRISP-DM, múltiples granularidades, agregaciones, fuga temporal, validación OOT, estabilidad y trabajo en equipo. -->

## Siglario

| Término | Definición usada en el proyecto |
|---|---|
| AUC | Área bajo la curva ROC; mide capacidad de ordenación. |
| Gini | Transformación del AUC usada para evaluar poder discriminatorio. |
| CRISP-DM | Metodología de minería de datos usada en el proyecto. |
| OOT | Validación fuera de tiempo (*out-of-time*). |
| `WEEK_NUM` | Variable de semana de observación utilizada para evaluación temporal. |
| *Drift* | Cambio en la población o relación entre variables y objetivo a través del tiempo. |
| PSI | Índice para medir cambio en la distribución de una población. |
| Fuga de información | Uso de información no disponible al momento real de realizar la predicción. |
| Calibración | Correspondencia entre probabilidades predichas y frecuencia observada del evento. |

## Referencias

<!-- Incluir referencias completas y consistentes. Como mínimo:
- Competición y datos de Kaggle Home Credit – Credit Risk Model Stability.
- Material docente de CRISP-DM.
- Documentación de las librerías/modelos utilizados.
- Documentos regulatorios o técnicos citados en el caso de negocio.
-->
