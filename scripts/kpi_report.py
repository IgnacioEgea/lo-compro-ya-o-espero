"""KPIs de uso y seguimiento del modelo, con datos SINTÉTICOS hasta que haya web.

Uso: python scripts/kpi_report.py
Escribe reports/kpis_sintetico.json (lo que leerá el panel /admin) y
reports/kpis_sintetico.md (resumen legible).
"""
import json
from pathlib import Path

from compro_o_espero import analytics, monitoring, synthetic_usage


def pct(x):
    return "—" if x is None else f"{100 * x:.1f} %"


uso = analytics.kpis(synthetic_usage.events())
verdicts, prices, reference = synthetic_usage.verdicts_and_prices()
modelo = monitoring.monitor(verdicts, prices, reference)
out = {"datos": "sintético", "uso": uso, "modelo": modelo}

Path("reports").mkdir(exist_ok=True)
Path("reports/kpis_sintetico.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

r, t = uso["resumen"], modelo["total"]
c, ref, val = t["clasificacion"], modelo["referencia_offline"], t["valor_usuario"]
L = ["# KPIs de la web (datos SINTÉTICOS)", "",
     "> Tráfico y veredictos inventados para construir el panel. No describen uso real.", "",
     f"Periodo de uso: {uso['periodo'][0]} a {uso['periodo'][1]}.", "",
     "## Uso", "",
     "| KPI | Valor |", "|---|---|",
     f"| Visitas (páginas vistas) | {r['visitas']:,} |",
     f"| Visitantes únicos por día (media) | {r['unicos_dia_medio']:.0f} |",
     f"| Sesiones | {r['sesiones']:,} |",
     f"| Búsquedas por sesión | {r['busquedas_por_sesion']:.2f} |",
     f"| Duración mediana (sesiones sin rebote) | {r['duracion_mediana_s']:.0f} s |",
     f"| Rebote | {pct(r['rebote'])} |",
     f"| Búsquedas sin resultado | {pct(r['busquedas_sin_resultado'])} |",
     f"| Clics a Steam por veredicto visto | {pct(r['clic_steam_por_veredicto'])} |", "",
     "### Embudo por sesión", "", "| Paso | Sesiones | % del total | % del paso anterior |", "|---|---|---|---|"]
L += [f"| {s['paso']} | {s['sesiones']:,} | {pct(s['pct_del_total'])} | {pct(s['pct_del_anterior'])} |"
      for s in uso["embudo"]]
L += ["", "### Funciones más usadas (% de sesiones)", ""]
L += [f"- {f['funcion']}: {pct(f['pct'])}" for f in uso["funciones_top"]]
L += ["", "### Clic a Steam según el veredicto", ""]
L += [f"- {v['veredicto']}: {v['vistos']:,} vistos, {pct(v['tasa_clic'])} van a Steam" for v in uso["veredictos"]]
L += ["", "## Modelo en producción", "",
      f"{t['vencidos']:,} de {t['veredictos']:,} veredictos ya tienen resultado (pasados 21 días).", "",
      "| Métrica | Producción | Test offline |", "|---|---|---|",
      f"| ROC AUC | {c['roc_auc']:.3f} | {ref.get('roc_auc', float('nan')):.3f} |",
      f"| Brier | {c['brier']:.3f} | {ref.get('brier', float('nan')):.3f} |",
      f"| ECE (calibración) | {c['ece']:.3f} | {ref.get('ece', float('nan')):.3f} |",
      f"| Tasa real de bajadas | {pct(c['prevalencia'])} | {pct(ref.get('prevalencia'))} |", "",
      f"Quien sigue el consejo ahorra de media un {pct(val['ahorro_neto_pct'])} neto "
      f"(máximo posible {pct(val['ahorro_maximo_posible_pct'])}); cuando dice *espera* acierta "
      f"el {pct(val['precision_espera'])} de las veces.", "",
      "### Por semana", "", "| Semana | Veredictos | Prob. media | Bajan de verdad | ROC AUC | ECE | PSI |",
      "|---|---|---|---|---|---|---|"]
for w in modelo["semanal"]:
    L.append(f"| {w['semana']} | {w['veredictos']} | {pct(w['prob_media'])} | {pct(w.get('tasa_bajada_real'))} | "
             f"{w['roc_auc']:.3f} | {w['ece']:.3f} | {w['psi']:.2f} |" if "roc_auc" in w else
             f"| {w['semana']} | {w['veredictos']} | {pct(w['prob_media'])} | pendiente | — | — | {w['psi']:.2f} |")
L += ["", "### Avisos", ""]
L += [f"- **{a['semana']}** ({a['tipo']}): {a['detalle']}" for a in modelo["avisos"]] or ["- Ninguno."]
L += ["", "Los datos sintéticos incluyen una deriva a propósito: desde el 13-10-2026 los juegos se "
      "rebajan menos de lo que el modelo aprendió. El PSI no la ve (el modelo predice lo mismo); la "
      "calibración sí, en cuanto vencen los primeros veredictos afectados. Fíjate en que el total "
      "acumulado sigue pareciendo bueno: por eso el panel mira semana a semana."]
Path("reports/kpis_sintetico.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("reports/kpis_sintetico.json y reports/kpis_sintetico.md")
