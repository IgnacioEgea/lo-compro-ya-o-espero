"""Convierte el informe de `model.train_and_evaluate` en Markdown legible.

El texto sirve de base para la sección "Cómo funciona" de la web.
"""
from __future__ import annotations

FEATURE_LABELS = {
    "days_to_next_seasonal": "Días hasta la próxima rebaja de temporada",
    "days_to_next_discount_event": "Días hasta el próximo evento con descuentos",
    "days_to_next_big": "Días hasta la rebaja de verano/invierno",
    "pub_max_cut_365": "Descuento máximo típico de la editora (último año)",
    "pub_frac_on_sale_365": "Tiempo que la editora pasa rebajada (último año)",
    "seasonal_rate": "Cuántas rebajas de temporada ha aprovechado el juego",
    "price_vs_min": "Precio de hoy frente a su mínimo histórico",
    "cut": "Descuento actual",
    "sales_365": "Rebajas del juego en el último año",
    "days_since_sale": "Días desde su última rebaja",
    "active_event_type": "Evento de Steam en curso",
    "frac_on_sale_365": "Tiempo que el juego pasa rebajado (último año)",
    "age_days": "Antigüedad del juego",
    "max_cut_ever": "Mayor descuento de su historia",
    "last_sale_cut": "Descuento de su última rebaja",
    "in_last_big_sale": "¿Entró en la última rebaja grande?",
    "days_in_state": "Días con el precio actual",
    "on_sale": "¿Está rebajado ahora?",
    "regular": "Precio base",
    "month": "Mes",
}


def _pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %"


def _f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def to_markdown(r: dict) -> str:
    synthetic = r["datos"] == "sintético"
    L = []
    title = "Informe del modelo"
    L.append(f"# {title} ({'DATOS SINTÉTICOS' if synthetic else 'datos reales'})\n")
    if synthetic:
        L.append("> **Aviso:** todo lo de abajo se ha medido sobre un histórico de precios "
                 "**inventado** (generado a partir del calendario real de rebajas de Steam). "
                 "Demuestra que el pipeline funciona y que no hay fuga de datos, pero **no** "
                 "dice cómo de bien predice con precios reales. Estas cifras no deben "
                 "publicarse como resultados del producto.\n")
    pt = r["particiones"]
    L.append("## Validación temporal\n")
    L.append(f"Pregunta: ¿habrá un precio más bajo en los próximos {r['horizonte_dias']} días?\n")
    L.append("| Partición | Días de decisión | Filas |\n|---|---|---|")
    for k in ("train", "valid", "test"):
        L.append(f"| {k} | {pt[k][0]} → {pt[k][1]} | {pt['filas'][k]:,} |")
    L.append(f"\nEntre particiones se purgan {pt['purga_dias']} días para que la ventana del "
             "objetivo no cruce el corte. Hiperparámetros, calibración y ajuste del intervalo "
             "se eligen en *valid*; *test* se evalúa una sola vez.\n")

    L.append("## ¿Bajará el precio? (clasificación, test)\n")
    L.append("| Modelo | ROC AUC | PR AUC | Brier | Brier skill | Log loss | ECE |\n|---|---|---|---|---|---|---|")
    names = {"tasa_base": "Tasa base", "calendario": "Regla de calendario",
             "gbm_sin_calibrar": "Gradient boosting", "gbm_calibrado": "Gradient boosting + isotónica"}
    for k, m in r["clasificacion_test"].items():
        L.append(f"| {names.get(k, k)} | {_f(m.get('roc_auc'))} | {_f(m.get('pr_auc'))} | "
                 f"{_f(m['brier'])} | {_f(m['brier_skill'])} | {_f(m['log_loss'])} | {_f(m['ece'])} |")
    prev = r["clasificacion_test"]["tasa_base"]["prevalencia"]
    L.append(f"\nPrevalencia en test: {_pct(prev)} de los días de decisión acaban con una bajada.\n")

    L.append("### Calibración (test, modelo calibrado)\n")
    L.append("Si el modelo dice 30 %, ¿baja de verdad el 30 % de las veces?\n")
    L.append("| Probabilidad predicha | n | Media predicha | Frecuencia real |\n|---|---|---|---|")
    for b in r["fiabilidad_test"]:
        L.append(f"| {b['desde']:.1f}–{b['hasta']:.1f} | {b['n']:,} | {_pct(b['prob_media'])} | "
                 f"{_pct(b['frecuencia_real'])} |")

    L.append("\n## Descuento esperado (regresión, test, solo cuando baja)\n")
    d = r["descuento_esperado_test"]
    L.append("| Métrica | Valor |\n|---|---|")
    L.append(f"| Error medio del modelo | {d['mae_modelo']:.1f} puntos |")
    L.append(f"| Error de \"repite su último descuento\" | {d['mae_repite_ultimo_descuento']:.1f} puntos |")
    L.append(f"| Error de \"mediana global\" | {d['mae_mediana_global']:.1f} puntos |")
    L.append(f"| Aciertos a ±10 puntos | {_pct(d['acierto_10_puntos'])} |")
    L.append(f"| Cobertura intervalo p10–p90 sin ajustar | {_pct(d['cobertura_p10_p90_sin_ajuste'])} |")
    L.append(f"| Cobertura con ajuste conformal (objetivo 80 %) | {_pct(d['cobertura_p10_p90_conformal'])} |")
    L.append(f"| Anchura media del intervalo | {d['anchura_media_intervalo']:.1f} puntos |")

    L.append("\n## ¿Cuánto ahorra quien sigue el consejo? (test)\n")
    L.append(f"Veredicto por valor esperado: espera si *probabilidad × ahorro si baja* supera "
             f"el coste de esperar ({_pct(r['coste_espera'], 0)} del precio).\n")
    L.append("| Estrategia | Dice «espera» | Precisión «espera» | Ahorro neto medio |\n|---|---|---|---|")
    dn = {"siempre_compra": "Comprar siempre ya", "siempre_espera": "Esperar siempre",
          "calendario": "Regla de calendario", "gbm_calibrado": "Modelo", "oraculo": "Oráculo (sabe el futuro)"}
    for k, m in r["decision_test"].items():
        L.append(f"| {dn.get(k, k)} | {_pct(m['dice_espera_pct'])} | {_pct(m['precision_espera'])} | "
                 f"{_pct(m['ahorro_neto_pct'])} |")
    L.append("\nSensibilidad al coste de esperar (ahorro neto medio):\n")
    L.append("| Coste de esperar | Modelo | Regla de calendario | Oráculo |\n|---|---|---|---|")
    for s in r["decision_sensibilidad_coste"]:
        L.append(f"| {_pct(s['coste_espera'], 0)} | {_pct(s['gbm_ahorro_neto_pct'])} | "
                 f"{_pct(s['calendario_ahorro_neto_pct'])} | {_pct(s['oraculo_ahorro_neto_pct'])} |")

    L.append("\n## Cortes (test, modelo calibrado)\n")
    L.append("| Situación | n | Prevalencia | ROC AUC | Brier |\n|---|---|---|---|---|")
    sn = {"a_precio_completo": "A precio completo", "ya_rebajado": "Ya rebajado",
          "rebaja_steam_en_21d": "Hay evento de Steam en 21 días",
          "sin_rebaja_steam_en_21d": "Sin evento de Steam en 21 días",
          "juego_con_menos_de_1_anio": "Juego con menos de 1 año"}
    for k, m in r["cortes_test"].items():
        L.append(f"| {sn.get(k, k)} | {m['n']:,} | {_pct(m['prevalencia'])} | {_f(m['roc_auc'])} | {_f(m['brier'])} |")

    L.append("\n## Qué mira el modelo (importancia por permutación, test)\n")
    L.append("Cuánto empeora el ROC AUC si se baraja cada variable.\n")
    L.append("| Variable | Caída de AUC |\n|---|---|")
    for imp in r["importancia_permutacion"][:12]:
        L.append(f"| {FEATURE_LABELS.get(imp['feature'], imp['feature'])} (`{imp['feature']}`) | "
                 f"{imp['caida_auc']:.4f} |")
    if synthetic:
        L.append("\nCon datos sintéticos es de esperar que el calendario domine: el generador "
                 "decide las rebajas sobre todo a partir de él.")
    L.append(f"\nHiperparámetros elegidos en valid: `{r['hiperparametros']}`\n")
    return "\n".join(L)
