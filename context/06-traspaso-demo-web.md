# Traspaso: demo web de riesgo crediticio

## Estado y alcance

La demo local funciona con el LightGBM v2 guardado. Permite elegir una de las diez solicitudes de prueba, calcular el **score crudo** en vivo y mostrar las ocho contribuciones SHAP de mayor magnitud, con una explicación y un desglose del margen. No reentrena, no lee OOT ni emite decisiones crediticias. Falta cerrar la presentación y realizar la aceptación en la máquina de quien expondrá.

- [Código de la pantalla y servidor local](../src/dm_credit/modeling/demo.py): HTML/CSS en el módulo, servidor estándar de Python, sin framework frontend.
- [Carga del modelo](../src/dm_credit/modeling/artifact.py): `load_artifact`, `.predict(frame)` y `.explain(frame)` sobre características E5.
- [Capítulo de implementación](../development/06-implementacion.md) y [reproducción del bundle](../results/modeling/explanations-v2/README.md).

## Arranque desde la raíz del repositorio

```sh
uv sync --locked
POLARS_MAX_THREADS=1 uv run --locked -m dm_credit.modeling.demo \
  --artifact .venv/lightgbm-v2-bundle \
  --test-matrix data/artifacts/preparation/E5-v2/feature_matrix__test.parquet
```

Abrir [127.0.0.1:8000](http://127.0.0.1:8000). El proceso solo escucha en la interfaz local. Si el puerto está ocupado, añadir `--port 8001` y abrir el puerto correspondiente; detener con `Ctrl+C`.

**Los archivos locales no llegan automáticamente con Git.** Conseguir o reconstruir el bundle (`manifest.json`, `model.txt`, `views.json`, `calibration.json`, `thresholds.json`) y la matriz E5 de prueba **sin `target`**. Si están en otra ruta, pasar esa ruta al comando. La copia usada en el desarrollo estaba en `.venv/data/artifacts/modeling/reconstruction-v2/preparation/masters/feature_matrix__test.parquet`; no asumir que existe en otra máquina. Guardar copia del bundle fuera de `.venv` antes de recrear el entorno. No hace falta `train` ni OOT para **arrancar** con esos dos insumos ya preparados.

## Guion breve para la exposición

1. Evaluar `57543`: la muestra sí incluye edad, tipo de ingreso y registros de solicitudes previas. Leer un factor positivo y uno negativo.
2. Evaluar `57631`: la solicitud existe en la base, pero no tiene filas en `test_person_1.parquet`. Mostrar que LightGBM puede puntuar con valores faltantes. **El aporte de edad explica cómo reaccionó el modelo a su ausencia**, no una edad inferida.
3. Abrir «Ver cómo se reconstruye el puntaje». El margen base más todas las contribuciones (incluidas las no mostradas) reconstruye el margen final. Los aportes están en log-odds, no en puntos porcentuales.

Los diez casos no tienen etiquetas. El score va de 0 a 1 y ordena riesgo relativo; no presentarlo como probabilidad confiable de incumplimiento. La [v2.1 recalibrada](../results/modeling/explanations-v2/RECALIBRACION-MOVIL.md) sigue siendo exploratoria y no sustituye el score de esta demo.

## Checklist de cierre

- [ ] Conseguir los dos insumos y arrancar la demo en la máquina de presentación.
- [x] Cambiar «Sin dato» por «No disponible en los datos de prueba» y explicar la ausencia también en el resumen cuando aparezca entre los aportes dominantes. Mantener el `0` explícito para los conteos. *(06/12: hecho en el rediseño.)*
- [x] Verificar que el selector y el resultado correspondan al mismo `case_id` al evaluar y al volver con el navegador. Si se cambia el selector sin evaluar, evitar que se confunda el resultado anterior con la selección nueva. *(06/12: el selector es ahora una lista de botones; cada clic evalúa y marca el caso, así que no puede quedar una selección sin evaluar.)*
- [x] Comprobar los diez casos contra el [CSV oficial del prototipo](../results/modeling/inference-v2/submission.csv) a la precisión de pantalla. *(06/12: 10/10 coinciden con el bundle reconstruido.)*
- [ ] Ensayar `57543` y `57631` en vivo.
- [ ] Revisar legibilidad en proyector, navegación con teclado y mensajes cuando falta un archivo o se solicita un caso inválido.
- [ ] Registrar quién reprodujo la demo, comando, casos mostrados, incidencias y una captura final para el informe.

**Validación ya realizada:** se renderizaron los diez casos usando los artefactos reales; se verificó la coincidencia de scores al redondeo de la pantalla, la presencia de ocho contribuciones por caso y el rechazo de un identificador inválido. Esto no sustituye el ensayo de aceptación en el navegador y máquina de presentación.
