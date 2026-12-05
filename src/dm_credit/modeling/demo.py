"""Demostración web local con artefactos de inferencia ya ajustados."""

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import exp
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import polars as pl

from dm_credit.modeling.artifact import load_artifact

STYLE = """
:root{color-scheme:light;--ink:#172643;--paper:#eff4fa;--line:#b7c7d8;--up:#a34324;--down:#265e98}
*{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--ink);font:1rem/1.55 system-ui,sans-serif}
main{max-width:64rem;margin:auto;padding:clamp(1rem,5vw,3.5rem)} small,output,.number{font-family:ui-monospace,monospace}
h1{font:clamp(2.3rem,7vw,4.5rem)/1.05 Georgia,serif;margin:.35em 0} h2{margin-bottom:.3em}
form,section{border-top:1px solid var(--line);padding-block:1.2rem} label{display:block;font-weight:650}
select,button{font:inherit;padding:.55rem .8rem;margin:.4rem .35rem .4rem 0;border:1px solid var(--ink);border-radius:.25rem}
button{background:var(--ink);color:white;cursor:pointer} :focus-visible{outline:3px solid var(--down);outline-offset:3px}
output{display:block;font-size:clamp(1.9rem,6vw,3rem);font-weight:700} ol{padding:0;list-style:none}
li{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(5rem,1fr) 5rem;gap:.6rem;align-items:center;margin:.7rem 0}
.feature{overflow-wrap:anywhere} .track{display:grid;grid-template-columns:1fr 1fr;height:1rem;align-items:center;background:linear-gradient(to right,transparent 49.7%,var(--line) 49.7% 50.3%,transparent 50.3%)}
.bar{height:.7rem;width:var(--width)} .up{grid-column:2;background:var(--up)} .down{grid-column:1;justify-self:end;background:var(--down)}
footer{border-top:1px solid var(--line);padding-top:1rem} p{max-width:68ch}
.readout{border-left:4px solid var(--down);padding-left:1rem;margin-block:1.4rem}
.feature small{display:block;font-family:inherit;color:#425473} summary{cursor:pointer}
@media(max-width:36rem){li .feature{grid-column:1/-1}li{grid-template-columns:minmax(0,1fr) 5rem}}
"""


FEATURE_LABELS = {
    "applprev_1__creationdate_885d__days_since_last__all": "Días desde la última solicitud previa",
    "applprev_1__dateactivated_425d__days_since_last__all": "Días desde la última activación previa",
    "applprev_1__dtlastpmt_581d__days_since_last__all": "Días desde el último pago del historial previo",
    "applprev_1__education_1138m__share_p33_146_175__all": "Proporción de solicitudes previas con un nivel educativo codificado",
    "applprev_1__employedfrom_700d__days_since_last__all": "Días desde el inicio de empleo más reciente registrado en solicitudes previas",
    "applprev_1__tenor_203l__max__all": "Plazo máximo de solicitudes previas",
    "applprev_1__tenor_203l__mean__all": "Plazo promedio de solicitudes previas",
    "applprev_1__tenor_203l__min__all": "Plazo mínimo de solicitudes previas",
    "applprev_2__children_per_parent_mean__all": "Promedio de registros asociados por solicitud previa",
    "credit_bureau_a_1__n_records": "Registros disponibles en la central de riesgo A",
    "person_1__birth_259d__age_years__all": "Edad del solicitante en años",
    "person_1__empl_employedfrom_271d__days_since_last__all": "Días desde el inicio de empleo registrado",
    "person_1__incometype_1044t__main__all": "Tipo de ingreso del solicitante",
    "person_1__type_25l__main__all": "Tipo de contacto registrado para el solicitante",
    "person_2__n_records": "Cantidad de registros de personas relacionadas",
    "tax_registry_c_1__n_records": "Registros disponibles en la fuente fiscal C",
}


def factor_label(feature):
    return escape(FEATURE_LABELS.get(feature, feature))


def strongest(evidence, positive):
    sign = 1 if positive else -1
    factors = evidence.filter(pl.col("shap_value") * sign > 0).head(2)
    if not factors.height:
        return "No hubo contribuciones en esta dirección."
    return "; ".join(
        f"{factor_label(feature)} ({value:+.3f})"
        for feature, value in factors.select("feature", "shap_value").iter_rows()
    )


def render(artifact, cases, selected=None):
    options = "".join(
        f'<option value="{escape(str(case))}"{" selected" if str(case) == selected else ""}>{escape(str(case))}</option>'
        for case in cases["case_id"]
    )
    result, status = (
        "<p>Selecciona una solicitud para calcular su puntaje y ver qué influyó en él.</p>",
        200,
    )
    if selected is not None:
        frame = cases.filter(pl.col("case_id").cast(pl.String) == selected)
        if frame.height != 1:
            result, status = '<p role="alert">Selecciona un caso de la lista.</p>', 400
        else:
            evidence = artifact.explain(frame, n_cases=1)
            score = evidence["raw_probability"][0]
            ordered = evidence.sort(pl.col("shap_value").abs(), descending=True)
            top = ordered.head(8)
            base = evidence["base_value"][0]
            base_score = (
                1 / (1 + exp(-base)) if base >= 0 else exp(base) / (1 + exp(base))
            )
            margin = evidence["raw_margin"][0]
            direction = (
                "por encima de"
                if margin > base
                else "por debajo de"
                if margin < base
                else "igual a"
            )
            remainder = ordered.slice(top.height)["shap_value"].sum()
            scale = top["shap_value"].abs().max() or 1
            bars = []
            for feature, original, value in top.select(
                "feature", "original_feature_value", "shap_value"
            ).iter_rows():
                bar_direction = "down" if value < 0 else "up"
                observed = escape(original) if original is not None else "Sin dato"
                bars.append(
                    f'<li><span class="feature" title="{escape(feature)}">{factor_label(feature)}'
                    f"<small>Valor registrado: {observed}</small></span>"
                    f'<span class="track" aria-hidden="true"><span class="bar {bar_direction}" '
                    f'style="--width:{abs(value) / scale:.2%}"></span></span>'
                    f'<span class="number">{value:+.3f}</span></li>'
                )
            result = (
                f'<section aria-labelledby="result"><h2 id="result">Solicitud {escape(selected)}</h2>'
                f'<output aria-label="Puntaje de riesgo">{score:.5f}</output>'
                f'<div class="readout"><h3>Cómo leer este resultado</h3>'
                f"<p>El puntaje quedó <strong>{direction}</strong> la referencia interna del modelo ({base_score:.5f} en la escala de 0 a 1). "
                "Esta referencia no es la tasa observada de incumplimiento ni un umbral de aprobación.</p>"
                f"<p><strong>Lo que más elevó la estimación:</strong> {strongest(ordered, True)}</p>"
                f"<p><strong>Lo que más redujo la estimación:</strong> {strongest(ordered, False)}</p></div>"
                "<h3>Detalle de las contribuciones</h3>"
                "<p>Izquierda: reducen la estimación. Derecha: la elevan. Las barras muestran contribuciones en log-odds, "
                "no cambios porcentuales. Algunos valores provienen de categorías codificadas por el dataset.</p>"
                f"<ol>{''.join(bars)}</ol>"
                "<details><summary>Ver cómo se reconstruye el puntaje</summary>"
                f"<p>Margen base {base:.5f} + aportes mostrados ({top['shap_value'].sum():+.5f}) "
                f"+ otros {ordered.height - top.height} aportes ({remainder:+.5f}) = margen final {margin:.5f} "
                f"(cifras redondeadas). El modelo transforma ese margen al puntaje {score:.5f}.</p>"
                "</details></section>"
            )
    return (
        status,
        f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Consulta de riesgo · Home Credit</title>
<style>{STYLE}</style></head><body><main><small>HOME CREDIT / DEMOSTRACIÓN ACADÉMICA</small>
<h1>Consulta de riesgo</h1><p>Explora cómo LightGBM puntúa una solicitud preparada y qué factores explican su resultado.</p>
<form method="get" action="/"><label for="case">Solicitud de prueba</label><select name="case" id="case">{options}</select>
<button>Evaluar solicitud</button></form>{result}
<footer>Datos de prueba sin etiquetas. El puntaje no es una probabilidad calibrada ni una decisión de crédito. Las contribuciones no implican causalidad.</footer>
</main></body></html>""",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--test-matrix", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        artifact = load_artifact(args.artifact)
        cases = pl.read_parquet(args.test_matrix)
        if not cases.height or "target" in cases.columns:
            raise ValueError("Se requiere una matriz de prueba no vacía y sin target.")
        artifact.predict(
            cases
        )  # validar esquema e identificadores antes de abrir el puerto
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path != "/":
                self.send_error(404)
                return
            selected = parse_qs(url.query, keep_blank_values=True).get("case", [None])[
                0
            ]
            status, page = render(artifact, cases, selected)
            data = page.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    try:
        with HTTPServer(("127.0.0.1", args.port), Handler) as server:
            print(
                f"Demo disponible en http://127.0.0.1:{server.server_port}", flush=True
            )
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
