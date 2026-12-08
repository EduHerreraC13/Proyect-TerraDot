"""Genera docs/index.html (página de resultados, GitHub Pages) a partir de la data oficial y de las predicciones
de VALIDACIÓN guardadas por los notebooks de train/ (modelos entrenados con datos anteriores al 16 jun 2024).
Uso:  python docs/generar_docs.py --repo https://github.com/TU_USUARIO/TU_REPO            (necesita data/*.npz y train/resultados, train/exp_resultados, train/exp2_resultados)
Solo se publican métricas agregadas y un extracto de 4 horas de validación con fines ilustrativos."""
import argparse, glob, json, os, re, shutil, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); AQUI = os.path.dirname(os.path.abspath(__file__))
ap.add_argument('--base', default=os.path.dirname(AQUI)); ap.add_argument('--out', default=AQUI); ap.add_argument('--repo', default='https://github.com/'); a = ap.parse_args()
B, T_ = a.base, lambda *p: os.path.join(a.base, *p)
tr, te, st = np.load(T_('data/train.npz')), np.load(T_('data/test.npz')), np.load(T_('data/static.npz'))
X, Y, tt = tr['X'], tr['Y'], tr['times'].astype(str); dem = st['dem']; glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
hh = np.array([int(s[-2:]) for s in tt]); v3 = np.where((tt >= '2024061600') & (hh % 3 == 0))[0]; trn = tt < '2024061600'; Y3, t3 = Y[v3], tt[v3]
OF = np.array([25.360, 2.0652, 2.6776, 2.0876]); VAR = ['RH', 'T', 'U', 'V']

def interp(Xt):  # GFS crudo -> grilla de 3 km (bilineal, fila 0 = sur)
    g = Xt[:, ::-1]; fi = np.interp(wlat, glat[::-1], np.arange(len(glat))); fj = np.interp(wlon, glon, np.arange(len(glon)))
    i0 = np.clip(fi.astype(int), 0, len(glat) - 2); j0 = np.clip(fj.astype(int), 0, len(glon) - 2); di = (fi - i0)[None, :, None, None]; dj = (fj - j0)[None, None, :, None]
    A, Bq, C, D = g[:, i0][:, :, j0], g[:, i0][:, :, j0 + 1], g[:, i0 + 1][:, :, j0], g[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1 - dj) + Bq * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(np.float32)

L = lambda d, n: np.mean([np.load(T_('train', d, f'{n}_s{s}_val.npy')) for s in (0, 1, 2)], 0)
PR = {'gfs': interp(X[v3]), 'cnn': L('resultados', 'stack3'), 'cl': L('resultados', 'convlstm'), 'solo': L('resultados', 'solo_t')}
clim = np.stack([Y[trn][hh[trn] == k].mean(0) for k in range(24)]); CR = np.sqrt(((clim[hh[v3]] - Y3) ** 2).mean((0, 1, 2)))
rm = lambda P: np.sqrt(((P - Y3) ** 2).mean((0, 1, 2)))
met = {k: dict(rmse=rm(P).round(4).tolist(), ratio=(rm(P) / CR).round(3).tolist(), propia=round(float(1 - (rm(P) / CR).mean()), 4), oficial=round(float(1 - (rm(P) / OF).mean()), 4)) for k, P in PR.items()}
fr = []
for thr, nom in ((273.15, 'T < 0 °C'), (276.15, 'T < 3 °C')):
    yt = Y3[..., 1] < thr; row = {'umbral': nom, 'n': int(yt.sum())}
    for k in ('gfs', 'cnn', 'cl'):
        pt = PR[k][..., 1] < thr; tp, fp, fn = (yt & pt).sum(), (~yt & pt).sum(), (yt & ~pt).sum(); row[k] = [round(float(tp / max(tp + fn, 1)), 3), round(float(tp / max(tp + fp, 1)), 3)]
    fr.append(row)
bands = [(0, 2500), (2500, 3500), (3500, 4500), (4500, 6000)]
elev = {'b': [f'{x}–{y} m' for x, y in bands], **{k: [round(float(np.sqrt(((PR[k][:, (dem >= x) & (dem < y), 1] - Y3[:, (dem >= x) & (dem < y), 1]) ** 2).mean())), 3) for x, y in bands] for k in ('gfs', 'cnn', 'cl')}}
hl = (hh[v3] - 5) % 24; hs = sorted(set(hl.tolist()))
hor = {'h': hs, **{k: [round(float(np.sqrt(((PR[k][hl == h, ..., 3] - Y3[hl == h, ..., 3]) ** 2).mean())), 3) for h in hs] for k in ('gfs', 'cnn', 'cl')}}
# curvas de entrenamiento desde las salidas guardadas del notebook de comparación
txt = ''; nbp = T_('train', 'comparacion_cnn_vs_convlstm.ipynb')
for c in json.load(open(nbp, encoding='utf-8'))['cells']:
    for o in c.get('outputs', []): txt += ''.join(o.get('text', []))
cv = {}
for arm, s, ep, sc in re.findall(r'\[(\w+)\s+s(\d)\] ép (\d+).*?score propia ([\d.]+)', txt): cv.setdefault(arm, {}).setdefault(int(ep), []).append(float(sc))
curv = {k: [round(float(np.mean(v[e])), 4) for e in sorted(v)] for k, v in cv.items()}
# cambio de estación
mes = ['02', '03', '04', '05', '06']; ct = np.array([s[4:6] for s in tt]); tm = np.array([s[4:6] for s in te['times'].astype(str)])
est = {'m': ['feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago'], 'wrf': [round(float(Y[ct == m][..., 0].mean()), 1) for m in mes] + [None, None],
       'gfs': [round(float(X[ct == m][:, 5:12, 4:8, 0].mean()), 1) for m in mes] + [round(float(te['X'][tm == m][:, 5:12, 4:8, 0].mean()), 1) for m in ('07', '08')]}
# extracto de 4 horas de validación (casos contrastantes)
ws = np.sqrt(Y3[..., 2] ** 2 + Y3[..., 3] ** 2).mean((1, 2)); mT = Y3[..., 1].mean((1, 2)); mR = Y3[..., 0].mean((1, 2)); pick = []
for lab, i in (('la más fría', mT.argmin()), ('la de más viento', ws.argmax()), ('la más húmeda', mR.argmax()), ('la más cálida', mT.argmax())):
    if i not in pick: pick.append(int(i)); 
    else: pick.append(int(np.argsort(mT)[len(pick)]))
rd = lambda A, v: np.round(A[..., v].astype(np.float64) - (273.15 if v == 1 else 0), 1).reshape(-1).tolist()
casos = []
for lab, i in zip(('la más fría', 'la de más viento', 'la más húmeda', 'la más cálida'), pick):
    d = pd.to_datetime(t3[i], format='%Y%m%d%H') - pd.Timedelta(hours=5)
    casos.append({'et': f'{d:%d/%m %Hh} · {lab}', 'v': [[rd(PR['gfs'][i], v), rd(PR['cnn'][i], v), rd(PR['cl'][i], v), rd(Y3[i], v)] for v in range(4)]})
D = dict(met=met, fr=fr, elev=elev, hor=hor, curv=curv, est=est, casos=casos, dem=np.round(dem).astype(int).reshape(-1).tolist(),
         lat=np.round(wlat, 3).tolist(), lon=np.round(wlon, 3).tolist(), n3=len(v3),
         lb=[['Starter sin cambios', 0.42782], ['CNN, 3 semillas (entrenado hasta 15 jun)', 0.43828], ['CNN, 5 semillas, todo el train', 0.46491], ['CNN con peso reciente, 5 semillas', 0.46657], ['Ensamble final de 10 redes', 0.46867]],
         arq=[['CNN base (stack3)', 0.3480, '—', 'referencia'], ['Solo la hora t', 0.3373, '+0.0091 a favor de apilar 3 h', 'mejora real (IC95 [+0.0052, +0.0132])'], ['ConvLSTM', 0.3305, '−0.0140', 'empeora (IC95 [−0.0176, −0.0105])'],
              ['5 horas de entrada', 0.3493, '+0.0008', 'sin diferencia demostrable'], ['Peso reciente', 0.3525, '+0.0031', 'sin diferencia demostrable'], ['50 épocas', 0.3556, '+0.0066', 'sin diferencia demostrable (IC95 [−0.0007, +0.0137])'],
              ['Tasa de aprendizaje 1e-3', 0.3329, '−0.0127', 'empeora (IC95 [−0.0165, −0.0090])'], ['CNN + peso reciente (6 redes)', 0.3546, '+0.0052', 'mejora, en parte por tener más redes']])
tpl = open(os.path.join(AQUI, 'plantilla.html'), encoding='utf-8').read()
open(os.path.join(a.out, 'index.html'), 'w', encoding='utf-8').write(tpl.replace('__DATA__', json.dumps(D, separators=(',', ':'))).replace('__REPO__', a.repo))
open(os.path.join(a.out, '.nojekyll'), 'w').close()
ej = T_('app', 'salidas', 'ejemplo_reporte_demo.html')
if os.path.exists(ej) and os.path.abspath(a.out) != os.path.dirname(ej): shutil.copy(ej, os.path.join(a.out, 'ejemplo_reporte_demo.html'))
print('docs/index.html', round(os.path.getsize(os.path.join(a.out, 'index.html')) / 1024), 'KB · casos:', [c['et'] for c in casos], '· curvas:', {k: len(v) for k, v in curv.items()})
