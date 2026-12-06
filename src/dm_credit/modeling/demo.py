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
:root{color-scheme:light;
--bg:#f4f6fb;--surface:#fff;--ink:#0f172a;--muted:#55627a;--line:#e2e8f0;--soft:#f8fafc;
--brand:#3730a3;--brand-soft:#eef2ff;--up:#c2410c;--up-soft:#fff3ec;--down:#0369a1;--down-soft:#ebf6fd;
--radius:14px;--shadow:0 1px 2px rgb(15 23 42/.05),0 8px 24px -12px rgb(15 23 42/.12)}
*{box-sizing:border-box} html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:1rem/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.num{font-variant-numeric:tabular-nums;font-family:ui-monospace,"SF Mono","Cascadia Mono",Menlo,monospace}
.skip{position:absolute;left:-999px}.skip:focus{left:1rem;top:1rem;background:var(--surface);padding:.5rem 1rem;z-index:9}
header.top{background:var(--surface);border-bottom:1px solid var(--line)}
.bar-in{max-width:76rem;margin:auto;padding:.9rem clamp(1rem,4vw,2rem);display:flex;align-items:center;gap:.75rem;flex-wrap:wrap}
.logo{display:grid;place-items:center;width:2.25rem;height:2.25rem;border-radius:10px;background:var(--brand);color:#fff}
.brand b{display:block;font-size:1.05rem} .brand span{font-size:.85rem;color:var(--muted)}
.badge{margin-left:auto;font-size:.8rem;font-weight:600;color:var(--brand);background:var(--brand-soft);padding:.3rem .7rem;border-radius:999px}
.layout{max-width:76rem;margin:auto;padding:clamp(1rem,4vw,2rem);display:grid;gap:1.5rem;grid-template-columns:17rem minmax(0,1fr);align-items:start}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:clamp(1.1rem,3vw,1.6rem)}
aside.card{position:sticky;top:1rem}
h1,h2,h3{line-height:1.2;margin:0} h2{font-size:1.5rem} h3{font-size:1.05rem;margin-bottom:.75rem}
.eyebrow{font-size:.75rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 .6rem}
.cases{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin:0}
.case{font:inherit;font-weight:600;min-height:44px;padding:.55rem;border:1px solid var(--line);border-radius:10px;background:var(--soft);color:var(--ink);cursor:pointer;transition:background .15s,border-color .15s,color .15s}
.case:hover{border-color:var(--brand);background:var(--brand-soft)}
.case[aria-current="true"]{background:var(--brand);border-color:var(--brand);color:#fff}
:focus-visible{outline:3px solid var(--brand);outline-offset:2px}
.hint{font-size:.85rem;color:var(--muted);margin:.9rem 0 0}
main{display:grid;gap:1.5rem;min-width:0}
.hero{display:grid;gap:1.25rem;grid-template-columns:minmax(0,1fr) auto;align-items:center}
.score{font-size:clamp(2.6rem,7vw,3.8rem);font-weight:700;line-height:1;letter-spacing:-.02em;margin:.35rem 0 .5rem}
.chip{display:inline-flex;align-items:center;gap:.35rem;font-size:.9rem;font-weight:600;padding:.35rem .75rem;border-radius:999px}
.chip.up{background:var(--up-soft);color:var(--up)} .chip.down{background:var(--down-soft);color:var(--down)} .chip.eq{background:var(--soft);color:var(--muted)}
.ref{border-left:1px solid var(--line);padding-left:1.25rem;color:var(--muted);font-size:.9rem}
.ref strong{display:block;color:var(--ink);font-size:1.4rem}
.drivers{display:grid;gap:1rem;grid-template-columns:1fr 1fr}
.driver{border-radius:12px;padding:1rem 1.1rem}
.driver.up{background:var(--up-soft)} .driver.down{background:var(--down-soft)}
.driver h3{display:flex;gap:.45rem;align-items:center;font-size:.95rem;margin-bottom:.5rem}
.driver.up h3{color:var(--up)} .driver.down h3{color:var(--down)}
.driver ul{margin:0;padding:0;list-style:none;display:grid;gap:.35rem;font-size:.95rem}
.driver li{display:flex;justify-content:space-between;gap:1rem}
.driver small.absent{display:block;font-size:.8rem;font-style:italic;color:var(--muted)}
.legend{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(7rem,1fr) 4.5rem;gap:1rem;max-width:none;font-size:.8rem;font-weight:600;margin:0 0 .25rem}
.legend .lr{display:flex;justify-content:space-between}
.legend .l{color:var(--down)} .legend .r{color:var(--up)}
ol.factors{margin:0;padding:0;list-style:none}
.factor{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(7rem,1fr) 4.5rem;gap:1rem;align-items:center;padding:.8rem 0;border-top:1px solid var(--line)}
.factor:first-child{border-top:0}
.fname{font-weight:600;overflow-wrap:anywhere} .fval{display:block;font-size:.85rem;font-weight:400;color:var(--muted)}
.fval.missing{font-style:italic}
.track{position:relative;height:.75rem;border-radius:999px;background:var(--soft)}
.track::after{content:"";position:absolute;left:50%;top:-.25rem;bottom:-.25rem;width:2px;background:#cbd5e1}
.fill{position:absolute;top:0;bottom:0;border-radius:999px;width:calc(var(--w)/2)}
.fill.up{left:50%;background:var(--up)} .fill.down{right:50%;background:var(--down)}
.fnum{text-align:right;font-weight:700} .fnum.up{color:var(--up)} .fnum.down{color:var(--down)}
.note{font-size:.85rem;color:var(--muted);margin:.75rem 0 0}
details{border-top:1px solid var(--line);margin-top:1rem;padding-top:.75rem}
summary{cursor:pointer;font-weight:600;color:var(--brand);min-height:44px;display:flex;align-items:center}
.eq{display:grid;gap:.15rem;margin:.5rem 0 0;max-width:30rem}
.eq div{display:flex;justify-content:space-between;gap:1rem;padding:.45rem .75rem;border-radius:8px}
.eq div:nth-child(odd){background:var(--soft)} .eq .total{font-weight:700;border-top:2px solid var(--ink);border-radius:0}
.empty{text-align:center;padding:clamp(2rem,6vw,4rem) 1.5rem}
.empty .logo{width:3.25rem;height:3.25rem;margin:0 auto 1rem;border-radius:14px}
.steps{display:flex;justify-content:center;gap:1.5rem;flex-wrap:wrap;margin:1.5rem 0 0;padding:0;list-style:none;color:var(--muted);font-size:.9rem}
.steps b{display:inline-grid;place-items:center;width:1.6rem;height:1.6rem;border-radius:50%;background:var(--brand-soft);color:var(--brand);margin-right:.4rem}
.alert{border-left:4px solid var(--up);background:var(--up-soft)}
footer{max-width:76rem;margin:auto;padding:0 clamp(1rem,4vw,2rem) 2rem;font-size:.85rem;color:var(--muted);display:flex;gap:.5rem;align-items:flex-start}
p{max-width:68ch}
@media(max-width:56rem){.layout{grid-template-columns:1fr}aside.card{position:static}.cases{grid-template-columns:repeat(5,1fr)}}
@media(max-width:36rem){.cases{grid-template-columns:repeat(2,1fr)}.hero,.drivers{grid-template-columns:1fr}.ref{border-left:0;padding-left:0}
.legend{display:block}.factor{grid-template-columns:minmax(0,1fr) 4.5rem}.factor .track{grid-column:1/-1;grid-row:2}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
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


LOGO = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/></svg>'
)
ARROW = {
    "up": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
    "down": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="M12 5v14M5 12l7 7 7-7"/></svg>',
}


def factor_label(feature):
    return escape(FEATURE_LABELS.get(feature, feature))


def strongest(evidence, positive):
    sign = 1 if positive else -1
    factors = evidence.filter(pl.col("shap_value") * sign > 0).head(2)
    if not factors.height:
        return "<li>No hubo contribuciones en esta dirección.</li>"
    return "".join(
        f"<li><span>{factor_label(feature)}"
        + (
            '<small class="absent">No disponible en los datos de prueba: '
            "el aporte refleja cómo reacciona el modelo a la ausencia</small>"
            if original is None
            else ""
        )
        + f'</span><span class="num">{value:+.3f}</span></li>'
        for feature, original, value in factors.select(
            "feature", "original_feature_value", "shap_value"
        ).iter_rows()
    )


def render(artifact, cases, selected=None):
    buttons = []
    for case in cases["case_id"]:
        case = str(case)
        current = ' aria-current="true"' if case == selected else ""
        buttons.append(
            f'<button class="case num" name="case" value="{escape(case)}"{current}>{escape(case)}</button>'
        )
    result, status = (
        f'<section class="card empty" aria-labelledby="empty"><div class="logo">{LOGO}</div>'
        '<h2 id="empty">Elige una solicitud para empezar</h2>'
        '<p style="margin:.6rem auto 0">Verás su puntaje de riesgo y los factores que más influyeron en él.</p>'
        '<ol class="steps"><li><b>1</b>Elige una solicitud</li><li><b>2</b>Lee el puntaje</li>'
        "<li><b>3</b>Revisa qué lo explica</li></ol></section>",
        200,
    )
    if selected is not None:
        frame = cases.filter(pl.col("case_id").cast(pl.String) == selected)
        if frame.height != 1:
            result, status = (
                '<section class="card alert" role="alert"><h2>Solicitud no encontrada</h2>'
                '<p style="margin:.5rem 0 0">Elige una de las solicitudes de la lista.</p></section>',
                400,
            )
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
            kind, direction = (
                ("up", "Por encima de la referencia")
                if margin > base
                else ("down", "Por debajo de la referencia")
                if margin < base
                else ("eq", "Igual a la referencia")
            )
            remainder = ordered.slice(top.height)["shap_value"].sum()
            scale = top["shap_value"].abs().max() or 1
            rows = []
            for feature, original, value in top.select(
                "feature", "original_feature_value", "shap_value"
            ).iter_rows():
                side = "down" if value < 0 else "up"
                observed = (
                    f'<span class="fval">Valor registrado: <span class="num">{escape(original)}</span></span>'
                    if original is not None
                    else '<span class="fval missing">No disponible en los datos de prueba</span>'
                )
                rows.append(
                    f'<li class="factor"><span class="fname" title="{escape(feature)}">{factor_label(feature)}{observed}</span>'
                    f'<span class="track" aria-hidden="true"><span class="fill {side}" style="--w:{abs(value) / scale:.2%}"></span></span>'
                    f'<span class="fnum num {side}">{value:+.3f}</span></li>'
                )
            arrow = ARROW.get(kind, "")
            result = (
                f'<section class="card" aria-labelledby="result"><div class="hero"><div>'
                f'<p class="eyebrow">Solicitud <span class="num">{escape(selected)}</span></p>'
                f'<h2 id="result">Puntaje de riesgo</h2>'
                f'<output class="score num" aria-label="Puntaje de riesgo" style="display:block">{score:.5f}</output>'
                f'<span class="chip {kind}">{arrow}{direction}</span></div>'
                f'<div class="ref">Referencia del modelo<strong class="num">{base_score:.5f}</strong>'
                "Escala de 0 a 1. No es la tasa de incumplimiento ni un umbral de aprobación.</div></div></section>"
                '<section class="drivers" aria-label="Factores principales">'
                f'<div class="driver up"><h3>{ARROW["up"]}Lo que más elevó el riesgo</h3><ul>{strongest(ordered, True)}</ul></div>'
                f'<div class="driver down"><h3>{ARROW["down"]}Lo que más lo redujo</h3><ul>{strongest(ordered, False)}</ul></div>'
                "</section>"
                '<section class="card" aria-labelledby="detail"><h3 id="detail">Los 8 factores con más peso</h3>'
                '<p class="legend" aria-hidden="true"><span></span><span class="lr"><span class="l">← Reducen</span><span class="r">Elevan →</span></span></p>'
                f'<ol class="factors">{"".join(rows)}</ol>'
                '<p class="note">Contribuciones en log-odds, no cambios porcentuales. Algunos valores son categorías codificadas por el dataset.</p>'
                "<details><summary>Ver cómo se reconstruye el puntaje</summary><div class=\"eq num\">"
                f"<div><span>Margen base</span><span>{base:.5f}</span></div>"
                f"<div><span>+ {top.height} aportes mostrados</span><span>{top['shap_value'].sum():+.5f}</span></div>"
                f"<div><span>+ otros {ordered.height - top.height} aportes</span><span>{remainder:+.5f}</span></div>"
                f'<div class="total"><span>= Margen final</span><span>{margin:.5f}</span></div>'
                f"<div><span>→ Puntaje</span><span>{score:.5f}</span></div></div>"
                '<p class="note">Cifras redondeadas. El modelo transforma el margen final en el puntaje.</p></details></section>'
            )
    return (
        status,
        f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Consulta de riesgo · Home Credit</title>
<style>{STYLE}</style></head><body><a class="skip" href="#contenido">Saltar al resultado</a>
<header class="top"><div class="bar-in"><span class="logo">{LOGO}</span>
<div class="brand"><b>Consulta de riesgo</b><span>Cómo puntúa LightGBM una solicitud y por qué</span></div>
<span class="badge">Demostración académica · Home Credit</span></div></header>
<div class="layout"><aside class="card" aria-labelledby="pick"><p class="eyebrow" id="pick">Solicitudes de prueba</p>
<form method="get" action="/" class="cases">{"".join(buttons)}</form>
<p class="hint">Haz clic en un identificador para evaluarlo.</p></aside>
<main id="contenido">{result}</main></div>
<footer><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true" style="flex:none;margin-top:.15rem"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>
<span>Datos de prueba sin etiquetas. El puntaje ordena el riesgo relativo; no es una probabilidad calibrada ni una decisión de crédito. Las contribuciones no implican causalidad.</span></footer>
</body></html>""",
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
