# Plan de medición (panel privado /admin)

Qué mide la web, cómo lo guarda y qué KPIs salen de ahí. El cálculo está en
`src/compro_o_espero/analytics.py` (uso) y `src/compro_o_espero/monitoring.py`
(modelo en producción).

## Privacidad: sin cookies y sin datos personales

- La web **no guarda nada en el navegador** (ni cookies, ni localStorage, ni sessionStorage).
  Por eso no hace falta banner de consentimiento (art. 22.2 LSSI / ePrivacy).
- El servidor calcula un **identificador anónimo diario**:
  `visitor = sha256(sal_del_día + IP + User-Agent)[:16]`.
  La sal es aleatoria, se genera cada día y **se borra al día siguiente**, así que nadie
  (ni yo) puede volver a la IP ni enlazar visitas de días distintos. La IP no se guarda.
- Solo se guardan país (de la cabecera de Cloudflare/Vercel), tipo de dispositivo y el
  dominio de procedencia, nunca la URL completa de quien te enlaza.
- Consecuencia honesta: **no se puede medir retención entre días** (quién vuelve). Es el
  precio de no pedir consentimiento. Sí se miden únicos por día y sesiones.

## Sesiones

No hay id de sesión en el navegador. Una sesión son los eventos del mismo `visitor`
sin pausas de más de 30 minutos (se calcula al analizar).

## Eventos (tabla `events`)

Columnas comunes: `ts` (UTC), `visitor`, `name`, `path`, `referrer` (dominio), `device`
(`mobile`/`desktop`/`tablet`), `country`, `appid` (si aplica), `props` (JSON pequeño).

| `name`          | Cuándo                                             | `props`                                   |
|-----------------|----------------------------------------------------|-------------------------------------------|
| `page_view`     | Carga de cualquier página                          | —                                         |
| `search`        | El usuario busca un juego                          | `{"q_len": 7, "results": 5}` (no el texto)|
| `verdict_view`  | Se muestra el veredicto de un juego                | `{"verdict": "espera", "source": "search"}`|
| `steam_click`   | Clic en "Ver en Steam"                             | `{"verdict": "compra ya"}`                   |
| `feature_use`   | Uso de una función secundaria                      | `{"feature": "grafico_precio"}`           |

Funciones previstas para `feature_use`: `grafico_precio`, `explicacion_modelo`,
`calendario_rebajas`, `compartir`, `cambiar_coste_espera`, `como_funciona`.

Del texto buscado solo se guarda la longitud y cuántos resultados hubo: así se ve si
la búsqueda falla (0 resultados) sin guardar lo que escribe la gente.

## Veredictos (tabla `verdicts`)

Uno por juego y día (no por usuario): `date`, `appid`, `price`, `regular`, `prob_drop`,
`expected_cut`, `cut_p10`, `cut_p90`, `verdict`, `model_version`. Pasados 21 días se cruza
con los precios diarios de Steam (`data/steam_prices/`) para saber si de verdad bajó.

## KPIs del panel

**Tráfico:** visitas (page views), visitantes únicos/día, sesiones, procedencia, dispositivo, país.
**Interacción:** búsquedas por sesión, duración mediana de sesión, rebote (sesiones de un solo
evento), búsquedas sin resultados.
**Embudo por sesión:** entra → busca → ve veredicto → va a Steam.
**Qué se usa:** juegos más consultados, funciones más usadas (% de sesiones), reparto de
veredictos y clic a Steam según el veredicto (¿la gente compra cuando le decimos "compra ya"?).
**Modelo en producción:** ROC AUC, Brier, calibración (ECE y curva), precisión de "espera",
ahorro real de quien sigue el consejo, por semana; PSI de las probabilidades frente a las
mismas fechas del año anterior (informativo).

Avisos (`monitoring.alerts`):
- **Concepto (rojo):** la tasa real de bajadas se aleja de la predicha con |z| ≥ 3 y al menos
  5 puntos. Detecta que los juegos ya no se rebajan como antes, que el PSI no ve.
- **Calibración / acierto (ámbar):** ECE por encima de lo que daría el azar con un modelo bien
  calibrado (simulado) o AUC 0,10 por debajo del offline, dos semanas seguidas.
- Los contrastes usan un veredicto por juego y semana: los de días seguidos comparten
  ventana y no son independientes (con todos, salían falsas alarmas).
- El PSI no avisa: con un calendario de rebajas que se mueve de un año a otro salta sin
  que el modelo falle.
