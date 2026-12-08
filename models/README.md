# models/

Pesos del **modelo final**: los mismos que generaron la submission de Kaggle y que carga el producto con `app/modelo.py`.

| Archivo | Contenido |
|---|---|
| `stack3_s0.pt` … `stack3_s4.pt` | 5 redes, entrenamiento estándar (una por semilla) |
| `stack3_rec_s0.pt` … `stack3_rec_s4.pt` | 5 redes, con más peso a las muestras recientes (vida media 45 días) |
| `normalizacion.pt` | Estadísticas de entrenamiento: media y desviación del GFS, climatología por hora, desviación de la anomalía |

- Cada red pesa ~0.6 MB; todo suma ~7 MB (muy por debajo del límite de 100 MB de GitHub), por eso no hay link externo.
- Las predicciones se obtienen **promediando las 10 redes**. Todas comparten `normalizacion.pt`, porque se entrenaron con los mismos datos.
- Se generan con `train/submission_notebook.ipynb` (ver el README principal, sección 5). `app/modelo.py` los carga todos con el patrón `*_s*.pt`.
