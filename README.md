# ¿Lo compro ya o espero?

Web que te dice si conviene comprar un juego de Steam ya o esperar a una rebaja,
con la probabilidad de que baje pronto y el descuento esperado.

## Estado
Fase de datos. Fuentes:
- **IsThereAnyDeal API**: histórico de cambios de precio (EUR, tienda Steam). Necesita clave.
- **Steam Store (appdetails, cc=es)**: precio actual; guardamos una foto diaria.
- **SteamSpy**: catálogo inicial de juegos de pago populares.
- **Calendario de rebajas** (`data/steam_sales_calendar.csv`): 168 eventos de Steam 2015–2027
  (temporada, Año Nuevo Lunar, Halloween, festivales temáticos, Next Fest), con fuente y estado
  por fila: `verificada`, `anunciada` (futura, publicada por Valve) o `inferida` (sin fuente
  comprobada). `sales_calendar.py` genera las features de calendario para el modelo.

## Puesta en marcha
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # y pon tu ITAD_API_KEY
pytest                    # tests con respuestas simuladas, sin red

python scripts/check_itad_history.py     # ¿cuántos años de histórico hay?
python scripts/build_catalog.py          # data/catalog.csv (~2 min)
python scripts/collect_steam_prices.py   # data/steam_prices/AAAA-MM-DD.csv
```

## Modelo
Pregunta: *¿habrá un precio más bajo en los próximos 21 días?* y, si lo hay, *¿de cuánto?*

```bash
python scripts/make_synthetic_history.py   # histórico SINTÉTICO (data/synthetic/)
python scripts/train_model.py              # reports/informe_sintetico.md + models/

# Con la clave de ITAD, el mismo pipeline con datos reales:
python scripts/fetch_itad_history.py       # data/itad/ (mismo esquema)
python scripts/train_model.py --data-dir data/itad --label real
```

- `synthetic.py`: histórico inventado sobre el calendario real de rebajas, con estilos
  por editora y rasgos por juego. **Las métricas con estos datos validan el código, no
  la capacidad predictiva real** (`reports/informe_sintetico.md` lo indica).
- `features.py`: features del juego (historial de rebajas, antigüedad, precio frente a
  su mínimo), de la editora (sin contar el propio juego) y del calendario. Solo usan
  información conocida en el día de decisión; un test lo comprueba alterando el futuro.
- `model.py`: validación temporal con purga de 21 días; tasa base y regla de
  calendario frente a gradient boosting; calibración isotónica; descuento esperado
  con intervalo p10–p90 ajustado con conformal; veredicto por valor esperado
  (*espera si probabilidad × ahorro supera el coste de esperar*).

## Panel privado de KPIs (/admin)
Plan de medición sin cookies en [`docs/plan_medicion.md`](docs/plan_medicion.md).

```bash
python scripts/kpi_report.py   # reports/kpis_sintetico.{json,md} con datos SINTÉTICOS
```

- `analytics.py`: visitas, únicos por día, sesiones, embudo, funciones y juegos más usados.
- `monitoring.py`: seguimiento del modelo en producción. Cruza cada veredicto con el precio
  real 21 días después: acierto, calibración, ahorro real y avisos de deriva.
- `synthetic_usage.py`: tráfico y veredictos inventados, con una deriva puesta a propósito
  para comprobar que los avisos la detectan.

## Estructura
```
src/compro_o_espero/   itad.py, steam.py, catalog.py, http.py, sales_calendar.py,
                       history.py, synthetic.py, features.py, model.py, report.py,
                       analytics.py, monitoring.py, synthetic_usage.py
scripts/               comandos de recogida de datos
tests/                 tests sin red
data/                  catálogo y datos recogidos
reports/               informes y métricas del modelo
```

Datos de precios: [IsThereAnyDeal](https://isthereanydeal.com). Catálogo: [SteamSpy](https://steamspy.com).
