"""Prueba rápida de la clave de ITAD: ¿cuántos años de histórico hay en EUR?

Uso: python scripts/check_itad_history.py            (juegos de ejemplo)
     python scripts/check_itad_history.py 1091500 413150
"""
import sys

from compro_o_espero.itad import ITADClient

# Cyberpunk 2077, Stardew Valley, Hades, The Witcher 3, Elden Ring
DEFAULT = [1091500, 413150, 1145360, 292030, 1245620]
appids = [int(a) for a in sys.argv[1:]] or DEFAULT

client = ITADClient()
for appid in appids:
    game = client.lookup_steam_appid(appid)
    if not game:
        print(f"{appid}: no encontrado en ITAD")
        continue
    hist = client.price_history(game["id"])
    if not hist:
        print(f"{game['title']}: sin histórico")
        continue
    ts = sorted(p.timestamp for p in hist)
    rebajas = sum(p.cut > 0 for p in hist)
    minimo = min(p.price for p in hist)
    print(f"{game['title']}: {len(hist)} cambios de precio, desde {ts[0][:10]} "
          f"hasta {ts[-1][:10]}, {rebajas} con descuento, mínimo {minimo} {hist[0].currency}")
