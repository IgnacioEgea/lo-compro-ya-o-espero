# Informe del modelo (DATOS SINTÉTICOS)

> **Aviso:** todo lo de abajo se ha medido sobre un histórico de precios **inventado** (generado a partir del calendario real de rebajas de Steam). Demuestra que el pipeline funciona y que no hay fuga de datos, pero **no** dice cómo de bien predice con precios reales. Estas cifras no deben publicarse como resultados del producto.

## Validación temporal

Pregunta: ¿habrá un precio más bajo en los próximos 21 días?

| Partición | Días de decisión | Filas |
|---|---|---|
| train | 2015-01-01 → 2022-12-10 | 171,219 |
| valid | 2023-01-01 → 2023-12-10 | 28,941 |
| test | 2024-01-01 → 2026-11-06 | 97,400 |

Entre particiones se purgan 21 días para que la ventana del objetivo no cruce el corte. Hiperparámetros, calibración y ajuste del intervalo se eligen en *valid*; *test* se evalúa una sola vez.

## ¿Bajará el precio? (clasificación, test)

| Modelo | ROC AUC | PR AUC | Brier | Brier skill | Log loss | ECE |
|---|---|---|---|---|---|---|
| Tasa base | 0.500 | 0.270 | 0.200 | -0.013 | 0.590 | 0.050 |
| Regla de calendario | 0.736 | 0.473 | 0.162 | 0.179 | 0.496 | 0.049 |
| Gradient boosting | 0.799 | 0.619 | 0.151 | 0.234 | 0.460 | 0.027 |
| Gradient boosting + isotónica | 0.798 | 0.601 | 0.151 | 0.236 | 0.465 | 0.021 |

Prevalencia en test: 27.0 % de los días de decisión acaban con una bajada.

### Calibración (test, modelo calibrado)

Si el modelo dice 30 %, ¿baja de verdad el 30 % de las veces?

| Probabilidad predicha | n | Media predicha | Frecuencia real |
|---|---|---|---|
| 0.0–0.1 | 30,658 | 3.7 % | 6.0 % |
| 0.1–0.2 | 16,433 | 13.4 % | 16.8 % |
| 0.2–0.3 | 20,661 | 27.2 % | 28.6 % |
| 0.3–0.4 | 11,929 | 37.5 % | 37.5 % |
| 0.4–0.5 | 4,853 | 44.0 % | 45.5 % |
| 0.5–0.6 | 2,912 | 53.3 % | 56.1 % |
| 0.6–0.7 | 3,561 | 63.3 % | 63.6 % |
| 0.7–0.8 | 577 | 72.5 % | 73.0 % |
| 0.8–0.9 | 2,685 | 83.2 % | 76.5 % |
| 0.9–1.0 | 3,131 | 92.9 % | 88.4 % |

## Descuento esperado (regresión, test, solo cuando baja)

| Métrica | Valor |
|---|---|
| Error medio del modelo | 4.9 puntos |
| Error de "repite su último descuento" | 5.8 puntos |
| Error de "mediana global" | 19.8 puntos |
| Aciertos a ±10 puntos | 88.2 % |
| Cobertura intervalo p10–p90 sin ajustar | 62.5 % |
| Cobertura con ajuste conformal (objetivo 80 %) | 83.3 % |
| Anchura media del intervalo | 16.1 puntos |

## ¿Cuánto ahorra quien sigue el consejo? (test)

Veredicto por valor esperado: espera si *probabilidad × ahorro si baja* supera el coste de esperar (5 % del precio).

| Estrategia | Dice «espera» | Precisión «espera» | Ahorro neto medio |
|---|---|---|---|
| Comprar siempre ya | 0.0 % | — | 0.0 % |
| Esperar siempre | 100.0 % | 27.0 % | -22.7 % |
| Regla de calendario | 73.7 % | 33.3 % | 12.1 % |
| Modelo | 63.3 % | 38.3 % | 12.2 % |
| Oráculo (sabe el futuro) | 27.0 % | 100.0 % | 15.1 % |

Sensibilidad al coste de esperar (ahorro neto medio):

| Coste de esperar | Modelo | Regla de calendario | Oráculo |
|---|---|---|---|
| 2 % | 14.6 % | 14.6 % | 15.9 % |
| 5 % | 12.2 % | 12.1 % | 15.1 % |
| 10 % | 9.3 % | 9.0 % | 13.7 % |
| 15 % | 6.9 % | 5.1 % | 12.4 % |
| 25 % | 3.7 % | 3.3 % | 9.8 % |

## Cortes (test, modelo calibrado)

| Situación | n | Prevalencia | ROC AUC | Brier |
|---|---|---|---|---|
| A precio completo | 83,810 | 30.7 % | 0.764 | 0.170 |
| Ya rebajado | 13,590 | 4.4 % | 0.864 | 0.033 |
| Hay evento de Steam en 21 días | 91,450 | 28.6 % | 0.784 | 0.159 |
| Sin evento de Steam en 21 días | 5,950 | 2.5 % | 0.819 | 0.023 |
| Juego con menos de 1 año | 5,367 | 21.2 % | 0.835 | 0.124 |

## Qué mira el modelo (importancia por permutación, test)

Cuánto empeora el ROC AUC si se baraja cada variable.

| Variable | Caída de AUC |
|---|---|
| Días hasta la próxima rebaja de temporada (`days_to_next_seasonal`) | 0.0809 |
| Días hasta el próximo evento con descuentos (`days_to_next_discount_event`) | 0.0225 |
| Descuento máximo típico de la editora (último año) (`pub_max_cut_365`) | 0.0221 |
| Cuántas rebajas de temporada ha aprovechado el juego (`seasonal_rate`) | 0.0139 |
| Precio de hoy frente a su mínimo histórico (`price_vs_min`) | 0.0116 |
| Descuento actual (`cut`) | 0.0101 |
| Días hasta la rebaja de verano/invierno (`days_to_next_big`) | 0.0076 |
| Rebajas del juego en el último año (`sales_365`) | 0.0072 |
| Días desde su última rebaja (`days_since_sale`) | 0.0061 |
| Evento de Steam en curso (`active_event_type`) | 0.0031 |
| Tiempo que el juego pasa rebajado (último año) (`frac_on_sale_365`) | 0.0030 |
| Tiempo que la editora pasa rebajada (último año) (`pub_frac_on_sale_365`) | 0.0025 |

Con datos sintéticos es de esperar que el calendario domine: el generador decide las rebajas sobre todo a partir de él.

Hiperparámetros elegidos en valid: `{'learning_rate': 0.05, 'max_leaf_nodes': 15, 'max_iter': 300, 'l2_regularization': 1.0}`
