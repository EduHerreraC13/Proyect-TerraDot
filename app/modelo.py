"""Modelo final del equipo: ensamble de 10 CNN que hace el downscaling GFS (27 km) -> mapas de 3 km.

Es EXACTAMENTE el mismo modelo con el que se generó el submission de Kaggle
(ver train/submission_notebook.ipynb): 5 semillas `stack3` + 5 semillas `stack3_rec`, promediadas.

Uso (desde la raíz del repositorio, con data/static.npz descargado de Kaggle):
    from app.modelo import cargar_ensamble
    ens = cargar_ensamble()
    P = ens.predecir(Xw, horas_utc)
        # Xw: (N,3,17,13,4) GFS CRUDO [t-2, t-1, t] en RH %, T K, U m/s, V m/s  (p. ej. gfs_forecast.make_windows)
        # horas_utc: (N,) hora UTC (0-23) de cada instante t
        # P: (N,70,35,4) = RH %, T K, U m/s, V m/s. Fila 0 = sur, columna 0 = oeste.
"""
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _grilla_y_relieve(static_path):
    """Grilla de interpolación GFS->WRF y relieve normalizado, a partir de data/static.npz."""
    st = np.load(static_path)
    dem = st['dem'].astype(np.float32)
    glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
    lat, lon = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (lat - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (lon - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
    demt = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32)[None, None]
    return grid, demt


class StarterNet(nn.Module):
    """CNN del modelo: 3 horas GFS apiladas + hora del día -> grid_sample a 70x35 + relieve -> decoder."""

    def __init__(self, grid, demt, w=64):
        super().__init__()
        self.register_buffer('grid', grid, persistent=False)
        self.register_buffer('dem', demt, persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x, h):
        B = x.shape[0]
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13), hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


class Ensamble:
    def __init__(self, nets, stats):
        self.nets, self.stats = nets, stats

    @torch.no_grad()
    def predecir(self, W_raw, horas_utc, bsz=64, recortar_rh=True):
        W_raw = np.asarray(W_raw, dtype=np.float32)
        horas_utc = np.asarray(horas_utc)
        mu, sd = self.stats['mu'].numpy(), self.stats['sd'].numpy()
        out = []
        for s in range(0, len(W_raw), bsz):
            x = torch.tensor((W_raw[s:s + bsz] - mu) / sd, dtype=torch.float32)
            h = torch.tensor(horas_utc[s:s + bsz], dtype=torch.long)
            preds = [(self.stats['clim'][h] + m(x, h.float()) * self.stats['asd']).numpy() for m in self.nets]
            out.append(np.mean(preds, 0))
        P = np.concatenate(out)
        if recortar_rh:
            P[..., 0] = np.clip(P[..., 0], 0, 100)   # humedad relativa física: 0-100 %
        return P


def cargar_ensamble(models_dir=None, static_path=None, patron='*_s*.pt', device='cpu'):
    models_dir = models_dir or os.path.join(RAIZ, 'models')
    static_path = static_path or os.path.join(RAIZ, 'data', 'static.npz')
    grid, demt = _grilla_y_relieve(static_path)
    stats = torch.load(os.path.join(models_dir, 'normalizacion.pt'), map_location=device)
    archivos = sorted(glob.glob(os.path.join(models_dir, patron)))
    assert archivos, f'no hay pesos {patron} en {models_dir}'
    nets = []
    for a in archivos:
        m = StarterNet(grid, demt).to(device)
        m.load_state_dict(torch.load(a, map_location=device))
        nets.append(m.eval())
    return Ensamble(nets, stats)
