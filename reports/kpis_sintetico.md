# KPIs de la web (datos SINTÉTICOS)

> Tráfico y veredictos inventados para construir el panel. No describen uso real.

Periodo de uso: 2026-09-28 a 2026-12-06.

## Uso

| KPI | Valor |
|---|---|
| Visitas (páginas vistas) | 12,196 |
| Visitantes únicos por día (media) | 79 |
| Sesiones | 6,758 |
| Búsquedas por sesión | 1.00 |
| Duración mediana (sesiones sin rebote) | 81 s |
| Rebote | 44.9 % |
| Búsquedas sin resultado | 8.0 % |
| Clics a Steam por veredicto visto | 22.6 % |

### Embudo por sesión

| Paso | Sesiones | % del total | % del paso anterior |
|---|---|---|---|
| Entra | 6,758 | 100.0 % | 100.0 % |
| Busca | 3,722 | 55.1 % | 55.1 % |
| Ve veredicto | 3,300 | 48.8 % | 88.7 % |
| Va a Steam | 1,073 | 15.9 % | 32.5 % |

### Funciones más usadas (% de sesiones)

- grafico_precio: 24.6 %
- explicacion_modelo: 15.4 %
- calendario_rebajas: 9.2 %
- como_funciona: 7.7 %
- cambiar_coste_espera: 5.7 %
- compartir: 4.1 %

### Clic a Steam según el veredicto

- compra ya: 3,248 vistos, 32.2 % van a Steam
- espera: 2,190 vistos, 8.3 % van a Steam

## Modelo en producción

11,371 de 14,550 veredictos ya tienen resultado (pasados 21 días).

| Métrica | Producción | Test offline |
|---|---|---|
| ROC AUC | 0.801 | 0.786 |
| Brier | 0.169 | 0.182 |
| ECE (calibración) | 0.067 | 0.032 |
| Tasa real de bajadas | 35.2 % | 40.2 % |

Quien sigue el consejo ahorra de media un 10.5 % neto (máximo posible 13.7 %); cuando dice *espera* acierta el 40.6 % de las veces.

### Por semana

| Semana | Veredictos | Prob. media | Bajan de verdad | ROC AUC | ECE | PSI |
|---|---|---|---|---|---|---|
| 2026-08-31 | 900 | 32.0 % | 33.7 % | 0.704 | 0.074 | 0.74 |
| 2026-09-07 | 1050 | 54.5 % | 57.8 % | 0.769 | 0.079 | 0.05 |
| 2026-09-14 | 1050 | 59.4 % | 61.5 % | 0.843 | 0.057 | 0.13 |
| 2026-09-21 | 1050 | 74.1 % | 74.7 % | 0.778 | 0.047 | 1.72 |
| 2026-09-28 | 1050 | 40.0 % | 39.7 % | 0.881 | 0.038 | 0.26 |
| 2026-10-05 | 1050 | 29.8 % | 28.9 % | 0.728 | 0.061 | 0.16 |
| 2026-10-12 | 1050 | 22.8 % | 15.3 % | 0.707 | 0.074 | 0.26 |
| 2026-10-19 | 1050 | 29.5 % | 17.3 % | 0.705 | 0.122 | 0.04 |
| 2026-10-26 | 1050 | 26.2 % | 14.9 % | 0.593 | 0.144 | 0.06 |
| 2026-11-02 | 1050 | 36.8 % | 19.4 % | 0.632 | 0.184 | 0.57 |
| 2026-11-09 | 1050 | 42.3 % | 23.4 % | 0.617 | 0.197 | 1.42 |
| 2026-11-16 | 1050 | 26.5 % | pendiente | — | — | 1.09 |
| 2026-11-23 | 1050 | 50.0 % | pendiente | — | — | 0.15 |
| 2026-11-30 | 1050 | 68.3 % | pendiente | — | — | 0.37 |

### Avisos

- **2026-10-26** (concepto): El modelo sobreestima las bajadas: predice 26%, bajan 15%
- **2026-11-02** (concepto): El modelo sobreestima las bajadas: predice 37%, bajan 19%
- **2026-11-02** (calibracion): ECE = 0.159 (un veredicto por juego) dos semanas seguidas por encima de lo esperable por azar (0.136)
- **2026-11-02** (acierto): ROC AUC 0.632 frente a 0.786 offline, dos semanas seguidas
- **2026-11-09** (concepto): El modelo sobreestima las bajadas: predice 42%, bajan 23%
- **2026-11-09** (calibracion): ECE = 0.207 (un veredicto por juego) dos semanas seguidas por encima de lo esperable por azar (0.139)
- **2026-11-09** (acierto): ROC AUC 0.617 frente a 0.786 offline, dos semanas seguidas

Los datos sintéticos incluyen una deriva a propósito: desde el 13-10-2026 los juegos se rebajan menos de lo que el modelo aprendió. El PSI no la ve (el modelo predice lo mismo); la calibración sí, en cuanto vencen los primeros veredictos afectados. Fíjate en que el total acumulado sigue pareciendo bueno: por eso el panel mira semana a semana.
