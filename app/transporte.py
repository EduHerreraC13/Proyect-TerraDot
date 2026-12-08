"""Riesgo de hielo en ruta para transporte de carga (Callejón de Huaylas).

Flujo:  GFS (Open-Meteo)  ->  ensamble de 10 CNN (mismo modelo de Kaggle)  ->  mapas de 3 km
        ->  muestreo a lo largo de la ruta  ->  semáforo por tramo y hora  ->  ventana de salida recomendada
        ->  reporte HTML (app/salidas/reporte_ruta.html)

Uso (desde la raíz del repositorio; necesita data/static.npz de Kaggle):
    python app/transporte.py --ruta app/rutas/demo_huaraz_caraz.csv              # GFS actual de Open-Meteo
    python app/transporte.py --ruta MI_RUTA.gpx --vel 35 --tramo-km 10
    python app/transporte.py --ruta ... --offline data/test.npz --desde 2024070200   # prueba sin internet

LÍMITES (también se imprimen en el reporte): el modelo predice la temperatura del AIRE a 2 m, no la del pavimento;
los umbrales son una hipótesis de trabajo a validar con un operador; sin lluvia ni nieve; solo hay cobertura dentro de
la grilla (lat -10.26..-8.40, lon -78.03..-77.10); el modelo se entrenó con feb-jun 2024.
"""
import argparse, csv, html, math, os, sys, datetime as dt
import xml.etree.ElementTree as ET
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import gfs_forecast                                      # noqa: E402
from modelo import cargar_ensamble, RAIZ                 # noqa: E402

# --- Umbrales (hipótesis de trabajo; el error típico de T del modelo en validación es ~0.95 K) ---
T_ALTO, T_MEDIO, RH_MEDIO = 0.0, 3.0, 70.0               # °C, °C, %
NIVELES = ['BAJO', 'MEDIO', 'ALTO']; COLORES = ['#2e9e4f', '#e8a317', '#d6362b']
# Evidencia medida en la validación 16–30 jun 2024 (data oficial, T<0 °C): ver README.
EVIDENCIA = {'GFS crudo': dict(recall=0.256, precision=0.219, rmse=3.67), 'Modelo (3 km)': dict(recall=0.523, precision=0.860, rmse=0.95)}


def nivel(T_c, RH):
    return 2 if T_c <= T_ALTO else (1 if (T_c <= T_MEDIO and RH >= RH_MEDIO) else 0)


# ------------------------------------------------------------------ ruta
def leer_ruta(path):
    pts = []
    if path.lower().endswith('.gpx'):
        for e in ET.parse(path).getroot().iter():
            if e.tag.endswith('trkpt') or e.tag.endswith('rtept'):
                pts.append((float(e.get('lat')), float(e.get('lon'))))
    else:
        with open(path, encoding='utf-8') as f:
            filas = [l for l in f if l.strip() and not l.lstrip().startswith('#')]
        for r in csv.DictReader(filas):
            pts.append((float(r['lat']), float(r['lon'])))
    assert len(pts) >= 2, 'la ruta necesita al menos 2 puntos'
    return np.array(pts)


def km_entre(a, b):
    R = 6371.0; p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def densificar(pts, paso_km=2.0):
    acum = np.r_[0, np.cumsum([km_entre(pts[i], pts[i + 1]) for i in range(len(pts) - 1)])]
    km = np.arange(0, acum[-1] + 1e-9, paso_km); km = np.unique(np.r_[km, acum[-1]])
    return km, np.interp(km, acum, pts[:, 0]), np.interp(km, acum, pts[:, 1])


# ------------------------------------------------------------------ datos
def obtener_gfs(a):
    if a.offline:
        d = np.load(a.offline); X, t = d['X'], d['times'].astype(str)
        i0 = int(np.where(t == a.desde)[0][0]) if a.desde else 0
        return X[max(i0 - 2, 0): i0 + a.horas], t[max(i0 - 2, 0): i0 + a.horas], True
    cache = os.path.join(AQUI, 'salidas', f'gfs_cache_{a.horas}h.npz')   # una caché por horizonte pedido
    try:
        X, t = gfs_forecast.get_gfs_forecast(forecast_hours=a.horas, cache_path=cache, cache_max_age_h=a.cache_h)
        return X, np.asarray(t).astype(str), False
    except Exception as e:                                # Open-Meteo falló: usar la última descarga guardada
        if os.path.exists(cache):
            d = np.load(cache); print(f'AVISO: Open-Meteo falló ({e}); se usa la última descarga guardada.')
            return d['X'], d['times'].astype(str), False
        raise


def bilineal_gfs(X, glat, glon, lat, lon):
    """GFS crudo (T,RH) en los puntos de la ruta, interpolado bilinealmente (sin modelo)."""
    fi = np.interp(lat, glat[::-1], np.arange(len(glat))); fj = np.interp(lon, glon, np.arange(len(glon)))
    i0 = np.clip(fi.astype(int), 0, len(glat) - 2); j0 = np.clip(fj.astype(int), 0, len(glon) - 2); di, dj = fi - i0, fj - j0
    Xs = X[:, ::-1]; g = lambda i, j: Xs[:, i, j, :]
    return (g(i0, j0) * ((1 - di) * (1 - dj))[None, :, None] + g(i0, j0 + 1) * ((1 - di) * dj)[None, :, None]
            + g(i0 + 1, j0) * (di * (1 - dj))[None, :, None] + g(i0 + 1, j0 + 1) * (di * dj)[None, :, None])


# ------------------------------------------------------------------ análisis
def analizar(a):
    st = np.load(a.static); dem = st['dem']; wlat, wlon, glat, glon = st['wrf_lats'], st['wrf_lons'], st['gfs_lats'], st['gfs_lons']
    pts = leer_ruta(a.ruta); km, lat, lon = densificar(pts)
    dlat, dlon = abs(wlat[1] - wlat[0]) / 2, abs(wlon[1] - wlon[0]) / 2
    dentro = (lat >= wlat.min() - dlat) & (lat <= wlat.max() + dlat) & (lon >= wlon.min() - dlon) & (lon <= wlon.max() + dlon)
    X, t, off = obtener_gfs(a)
    Xw, tw = gfs_forecast.make_windows(X, t); tw = np.asarray(tw).astype(str)
    Xw, tw, X = Xw[2:], tw[2:], X[2:]                      # las 2 primeras horas son pasado (solo sirven de contexto)
    horas = np.array([int(s[-2:]) for s in tw])
    ens = cargar_ensamble(static_path=a.static); P = ens.predecir(Xw, horas)          # (N,70,35,4)
    ri = np.abs(wlat[None, :] - lat[:, None]).argmin(1); ci = np.abs(wlon[None, :] - lon[:, None]).argmin(1)
    Tm = P[:, ri, ci, 1] - 273.15; RHm = P[:, ri, ci, 0]                                # modelo: (N, puntos)
    G = bilineal_gfs(X, glat, glon, lat, lon); Tg = G[..., 1] - 273.15; RHg = G[..., 0]   # GFS crudo
    elev = dem[ri, ci]
    # tramos
    tr = (km // a.tramo_km).astype(int); ntr = tr.max() + 1
    L = lambda T, RH: np.array([[max(nivel(T[h, j], RH[h, j]) for j in np.where((tr == k) & dentro)[0]) if ((tr == k) & dentro).any() else -1
                                 for k in range(ntr)] for h in range(len(tw))])
    Lm, Lg = L(Tm, RHm), L(Tg, RHg)
    Tmin = np.array([[Tm[h, (tr == k) & dentro].min() if ((tr == k) & dentro).any() else np.nan for k in range(ntr)] for h in range(len(tw))])
    return dict(km=km, lat=lat, lon=lon, dentro=dentro, elev=elev, tr=tr, ntr=ntr, tw=tw, Lm=Lm, Lg=Lg, Tmin=Tmin, offline=off, km_total=km[-1])


def salidas(r, vel):
    """Para cada hora de salida: nivel máximo que enfrentaría el camión a lo largo de la ruta."""
    idx = {s: i for i, s in enumerate(r['tw'])}; fmt = '%Y%m%d%H'; out = []
    for s in r['tw']:
        t0 = dt.datetime.strptime(s, fmt); peor, ok = 0, True
        for k in range(r['ntr']):
            if not (r['tr'] == k).any(): continue
            km_k = r['km'][r['tr'] == k].mean(); sk = (t0 + dt.timedelta(hours=round(km_k / vel))).strftime(fmt)
            if sk not in idx: ok = False; break
            n = r['Lm'][idx[sk], k]
            if n >= 0: peor = max(peor, n)
        out.append(peor if ok else -1)
    return out


# ------------------------------------------------------------------ reporte HTML
def loc(s):  # UTC -> hora de Perú (UTC-5)
    return dt.datetime.strptime(s, '%Y%m%d%H') - dt.timedelta(hours=5)


def reporte(r, a, ruta_html):
    tw, ntr = r['tw'], r['ntr']; sal = salidas(r, a.vel); n_dentro = r['dentro'].mean() * 100
    head = ''.join(f'<th title="{loc(s):%Y-%m-%d %H:%M} (Perú)">{loc(s):%d/%m<br>%Hh}</th>' for s in tw)
    celdas = []
    for k in range(ntr):
        sel = r['tr'] == k; k0, k1 = r['km'][sel].min(), r['km'][sel].max(); e = r['elev'][sel]
        fila = f'<th class="l">km {k0:.0f}–{k1:.0f}<br><small>{e.min():.0f}–{e.max():.0f} m</small></th>'
        for h in range(len(tw)):
            n = r['Lm'][h, k]
            fila += ('<td class="na" title="fuera de cobertura">–</td>' if n < 0 else
                     f'<td style="background:{COLORES[n]}" title="{NIVELES[n]} · Tmín {r["Tmin"][h, k]:.1f} °C"></td>')
        celdas.append(f'<tr>{fila}</tr>')
    tira = ''.join('<td class="na">?</td>' if n < 0 else f'<td style="background:{COLORES[n]}" title="{NIVELES[n]}"></td>' for n in sal)
    libres = [loc(tw[i]).strftime('%d/%m %Hh') for i, n in enumerate(sal) if n == 0]
    rec = (f'Salidas sin riesgo (BAJO en todo el trayecto): <b>{", ".join(libres[:12])}{"…" if len(libres) > 12 else ""}</b>' if libres else
           '<b>No hay salidas completamente sin riesgo en el periodo.</b> Elegir las de nivel MEDIO y prever cadenas o convoy.')
    valid = (r['Lm'] >= 0) & (r['Lg'] >= 0); difiere = ((r['Lm'] != r['Lg']) & valid).sum()
    gfs_pierde = ((r['Lm'] == 2) & (r['Lg'] < 2) & valid).sum(); alto_m = ((r['Lm'] == 2) & valid).sum()
    ev = ''.join(f'<tr><td>{k}</td><td>{v["recall"]*100:.0f} %</td><td>{v["precision"]*100:.0f} %</td><td>{v["rmse"]:.2f} K</td></tr>' for k, v in EVIDENCIA.items())
    W = 560; E = r['elev']; pl = ' '.join(f'{r["km"][i]/r["km_total"]*W+30:.1f},{110-(E[i]-E.min())/max(E.max()-E.min(),1)*90:.1f}' for i in range(len(E)))
    aviso = '' if n_dentro >= 99.5 else f'<p class="warn">⚠ Solo {n_dentro:.0f} % de la ruta está dentro de la zona de cobertura del modelo; el resto se muestra como “–” y no se evalúa.</p>'
    demo = '<p class="warn">Datos de prueba sin conexión (archivo de test, 2024), no es un pronóstico actual.</p>' if r['offline'] else ''
    css = ('body{font:15px/1.5 system-ui,sans-serif;margin:0;padding:16px;max-width:1100px;margin:auto;color:#1b1f24}h1{font-size:1.4rem;margin:.2em 0}'
           'table{border-collapse:collapse}th,td{font-size:11px;padding:0}td{width:15px;height:20px;border:1px solid #fff}th{font-weight:600;color:#555;padding:2px 3px}'
           'th.l{text-align:left;white-space:nowrap;padding-right:8px}.na{background:#ddd;text-align:center;color:#888}.wrap{overflow-x:auto}'
           '.warn{background:#fff4d6;border-left:4px solid #e8a317;padding:6px 10px}.box{background:#f3f5f8;border-radius:8px;padding:8px 12px;margin:10px 0}'
           'table.ev td,table.ev th{font-size:13px;padding:4px 10px;width:auto;height:auto;border-bottom:1px solid #ddd}small{font-weight:400;color:#777}'
           '@media print{.wrap{overflow:visible}body{padding:0}}')
    doc = f'''<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Riesgo de hielo en ruta</title><style>{css}</style></head><body>
<h1>Riesgo de hielo en ruta · {html.escape(os.path.basename(a.ruta))}</h1>
<p>{r["km_total"]:.0f} km · {ntr} tramos de {a.tramo_km:.0f} km · velocidad supuesta {a.vel:.0f} km/h · horas en <b>hora de Perú</b> · generado {dt.datetime.now():%Y-%m-%d %H:%M}</p>{demo}{aviso}
<div class="box">{rec}</div>
<h2>Hora de salida recomendada</h2><p>Cada casilla es una hora de salida; su color es el peor nivel que enfrentaría el camión a lo largo de toda la ruta.</p>
<div class="wrap"><table><tr>{head}</tr><tr>{tira}</tr></table></div>
<h2>Semáforo por tramo y hora (modelo a 3 km)</h2>
<p><span style="color:{COLORES[0]}">■</span> BAJO &nbsp; <span style="color:{COLORES[1]}">■</span> MEDIO (T ≤ {T_MEDIO:.0f} °C y RH ≥ {RH_MEDIO:.0f} %) &nbsp; <span style="color:{COLORES[2]}">■</span> ALTO (T ≤ {T_ALTO:.0f} °C). Pase el cursor para ver la temperatura mínima del tramo.</p>
<div class="wrap"><table><tr><th></th>{head}</tr>{''.join(celdas)}</table></div>
<h2>Perfil de altitud</h2><svg viewBox="0 0 620 130" width="100%"><polyline fill="none" stroke="#345" stroke-width="2" points="{pl}"/>
<text x="30" y="125" font-size="11" fill="#555">km 0</text><text x="{W-10}" y="125" font-size="11" fill="#555">km {r["km_total"]:.0f}</text>
<text x="30" y="12" font-size="11" fill="#555">{E.max():.0f} m (máx.) · {E.min():.0f} m (mín.), relieve de celdas de 3 km</text></svg>
<h2>¿Qué aporta el modelo de 3 km frente al GFS crudo de 27 km?</h2>
<p>En esta ruta y periodo, el GFS crudo y el modelo dan un nivel distinto en <b>{difiere}</b> de {int(valid.sum())} combinaciones tramo-hora; el modelo marca ALTO en {alto_m} y el GFS crudo no lo marcaría en <b>{gfs_pierde}</b> de ellas.</p>
<p>Evidencia medida en la validación de la competencia (16–30 jun 2024, data oficial, helada = T &lt; 0 °C):</p>
<table class="ev"><tr><th></th><th>Heladas detectadas</th><th>Alertas acertadas</th><th>Error de T</th></tr>{ev}</table>
<h2>Límites</h2><ul><li>El modelo estima la temperatura del <b>aire a 2 m</b>, no la del pavimento; los umbrales son una hipótesis de trabajo y deben validarse con un operador.</li>
<li>No incluye lluvia, nieve ni niebla; cobertura solo dentro de la grilla (lat −10.26 a −8.40, lon −78.03 a −77.10).</li>
<li>Entrenado con feb–jun 2024; fuera de esa época (p. ej. temporada húmeda) su fiabilidad no está validada. La confianza del GFS baja con el horizonte.</li>
<li>La altitud mostrada es el promedio de celdas de 3 km, no la cota exacta de la carretera.</li></ul></body></html>'''
    open(ruta_html, 'w', encoding='utf-8').write(doc)
    return dict(salidas_libres=len(libres), horas=len(tw), difiere=int(difiere), gfs_pierde=int(gfs_pierde), alto_modelo=int(alto_m), cobertura=n_dentro)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ruta', required=True); p.add_argument('--static', default=os.path.join(RAIZ, 'data', 'static.npz'))
    p.add_argument('--horas', type=int, default=72); p.add_argument('--vel', type=float, default=40.0, help='km/h')
    p.add_argument('--tramo-km', type=float, default=10.0); p.add_argument('--cache-h', type=float, default=3.0)
    p.add_argument('--offline'); p.add_argument('--desde'); p.add_argument('--salida', default=os.path.join(AQUI, 'salidas', 'reporte_ruta.html'))
    a = p.parse_args(); os.makedirs(os.path.dirname(a.salida), exist_ok=True)
    res = reporte(analizar(a), a, a.salida); print('reporte:', a.salida, res)


if __name__ == '__main__':
    main()
