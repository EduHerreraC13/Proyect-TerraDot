# Hackathon IA PUCP 2026 · TerraDot

**DSC PUCP × Grupo de Inteligencia Artificial PUCP (IA-PUCP)**

Modelo de IA que convierte el pronóstico global del clima (GFS, celdas de ~27 km) en mapas de **3 km** de humedad relativa, temperatura y viento para la Cordillera Blanca (Áncash), y un producto que lo lleva a un usuario concreto.

**Equipo:** Terradot
**Integrantes:** Herrera Chirinos Ayrton Eduardo, Martinez Colmenares Victor Jeremy, Malaver Cataño Raul Fabrizio
**Video pitch:** [Ver en YouTube](https://www.youtube.com/watch?v=GLo7AMLqEhg).
**Reporte del producto:** [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md)

## Evaluación rápida del producto

El entorno `.venv` es local a cada computadora: no se sube a GitHub ni se comparte. El jurado clona el repositorio y crea su propio entorno. No necesita entrenar el modelo: los pesos finales están en `models/`.

Requisitos: Python 3.10 o superior, conexión a internet para el pronóstico actual y acceso a los datos oficiales de Kaggle. El producto solo necesita `data/static.npz`; descárgalo desde la competencia siguiendo [`data/README.md`](data/README.md). No publiques ese archivo ni credenciales de Kaggle.

Desde la raíz del repositorio, crea el entorno e instala las dependencias:

```powershell
# Windows PowerShell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# Linux o macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ejecuta el producto con el GFS actual de Open-Meteo:

```bash
python app/transporte.py --ruta app/rutas/demo_huaraz_conococha.csv
```

El informe se genera en `app/salidas/reporte_ruta.html`. Para probar sin conexión se necesita además `data/test.npz`; el resultado será una demostración histórica de 2024, no un pronóstico actual:

```bash
python app/transporte.py --ruta app/rutas/demo_huaraz_conococha.csv --offline data/test.npz --desde 2024072012 --horas 72
```

### Prueba del producto con datos actuales

El 8 de diciembre de 2026, a las 16:27 (hora de Perú, UTC−5), se ejecutó el flujo completo con la ruta de demostración Huaraz–Conococha. Se usó `--cache-h 0` para solicitar una descarga nueva a Open-Meteo, y la consola terminó sin errores ni aviso de uso del respaldo en caché:

```powershell
.\.venv\Scripts\python.exe app\transporte.py `
  --ruta app\rutas\demo_huaraz_conococha.csv `
  --horas 72 --cache-h 0 `
  --salida app\salidas\reporte_ruta_live.html
```

El reporte generado analiza una ruta aproximada de 73 km en 8 tramos, con 100 % de cobertura. Incluye 72 horas de pronóstico, desde el 8 de diciembre a las 16:00 hasta el 11 de diciembre a las 15:00 (hora de Perú), el semáforo por tramo y hora, los horarios de salida y el perfil de altitud. En esta ejecución el modelo no marcó tramos ALTO; las alertas son estimaciones basadas en temperatura del aire a 2 m y no una detección confirmada de hielo en la carretera.

Evidencia: [consola](app/salidas/Capturas_guardadas/console.png) · [reporte](app/salidas/Capturas_guardadas/reporte_ruta_prueba.png).

La hora indicada corresponde a la generación del reporte; el cliente actual no registra por separado la hora de inicialización o actualización del ciclo GFS de Open-Meteo. Las dos casillas `?` al final de la matriz de salidas indican que no hay suficientes horas de pronóstico para evaluar la llegada a todos los tramos para esas salidas; no representan una alerta ni una detección de datos faltantes en los tramos mostrados.

Esta prueba verifica el funcionamiento técnico de la integración y generación del reporte en esa ejecución. No valida la precisión del pronóstico, no demuestra disponibilidad continua de Open-Meteo y no representa una detección directa de hielo.

`requirements.txt` fija las versiones del entorno `.venv` usado para validar el producto. La reproducción completa del notebook debe comprobarse aparte con los archivos oficiales descargados de Kaggle (ver sección 5).

## 1. Producto: riesgo de hielo en ruta para transporte de carga

**Para quién:** el jefe de despacho de una empresa de transporte de carga que opera en el Callejón de Huaylas y rutas de altura cercanas. **Decisión:** a qué hora salen los camiones y en qué tramos prever cadenas, retraso o convoy, porque el hielo puede paralizar la operación.

Dado el trazo de una ruta (CSV con `lat,lon` o archivo `.gpx`), el producto descarga el GFS actual de Open-Meteo, lo pasa por el **ensamble de 10 redes** (`app/modelo.py`, los mismos pesos de Kaggle) y muestrea los mapas de 3 km a lo largo de la ruta. Entrega un reporte HTML con:
- **Hora de salida recomendada:** el peor nivel de riesgo que enfrentaría el camión a lo largo de todo el trayecto, según su velocidad.
- **Semáforo por tramo y por hora** (BAJO / MEDIO / ALTO), con la temperatura mínima de cada tramo.
- **Perfil de altitud** y una comparación explícita con el **GFS crudo de 27 km**.
- Aviso de **cobertura**: los tramos fuera de la zona del modelo se marcan, no se extrapolan.

```bash
# desde la raíz del repositorio; necesita data/static.npz (ver sección 4)
python app/transporte.py --ruta app/rutas/demo_huaraz_conococha.csv        # GFS actual de Open-Meteo
python app/transporte.py --ruta MI_RUTA.gpx --vel 35 --tramo-km 10          # tu propia ruta
# prueba sin internet, con datos de test de la competencia:
python app/transporte.py --ruta app/rutas/demo_huaraz_conococha.csv --offline data/test.npz --desde 2024072012 --horas 72
```

El reporte se guarda en `app/salidas/reporte_ruta.html`. Ejemplo ya generado: [`app/salidas/ejemplo_reporte_demo.html`](app/salidas/ejemplo_reporte_demo.html) (datos de test de 2024, ventana de 72 h elegida por ser la que más heladas tiene). Si Open-Meteo falla, usa la última descarga guardada.

**Evidencia** (validación 16–30 jun 2024, data oficial, helada = T < 0 °C):

| | Heladas detectadas | Alertas acertadas | Error de T |
|---|---|---|---|
| GFS crudo (27 km, interpolado) | 26 % | 22 % | 3.67 K |
| **Modelo (3 km)** | **52 %** | **86 %** | **0.95 K** |

**Límites:** el modelo estima la temperatura del *aire* a 2 m, no la del pavimento; los umbrales (ALTO: T ≤ 0 °C; MEDIO: T ≤ 3 °C con RH ≥ 70 %) son una hipótesis de trabajo que debe validarse con un operador; no incluye lluvia, nieve ni niebla. Las rutas de `app/rutas/` son **líneas rectas de demostración con coordenadas aproximadas, no el trazo real de la carretera**.

## 2. El modelo

CNN encoder–decoder: toma 3 horas seguidas del GFS (t−2, t−1, t) y la hora del día, las procesa a resolución GFS (17×13), las interpola a la grilla de 3 km (70×35) y las combina con el relieve (DEM) y 8 mapas estáticos aprendidos para predecir la anomalía respecto a la climatología horaria de RH, T, U y V. Cada red tiene 143,956 parámetros (~0.6 MB).

**Modelo final = ensamble de 10 redes** (promedio de sus predicciones):
- 5 semillas `stack3`: entrenamiento estándar.
- 5 semillas `stack3_rec`: igual, pero las muestras recientes pesan más (vida media de 45 días).

Todas se entrenaron con **todo el train** (18 feb – 30 jun 2024), solo con la data oficial.

| Submission (leaderboard público de Kaggle) | Score |
|---|---|
| `starter_notebook` sin cambios (referencia) | 0.42782 |
| `stack3`, 5 semillas | 0.46491 |
| `stack3_rec`, 5 semillas | 0.46657 |
| **Ensamble de las 10 redes** (`submission.csv`) | **0.46867** |

El ranking que cuenta es el leaderboard privado, que se revela al cierre. El detalle de lo que se probó está en `train/` (ver `train/README.md`) y en el reporte.

## 3. Estructura

```text
├── README.md
├── REPORTE_PRODUCTO.md
├── requirements.txt
├── data/                          ← aquí bajas la data de Kaggle (no se sube a GitHub)
├── train/
│   ├── submission_notebook.ipynb  ← ENTREGABLE: entrena el modelo y genera el submission.csv
│   ├── starter_notebook.ipynb     ← baseline original de la organización (referencia)
│   └── (comparativas y experimentos: ver train/README.md)
├── docs/                          ← página de resultados (GitHub Pages)
├── models/                        ← 10 pesos (*_s*.pt) + normalizacion.pt (~7 MB)
└── app/
    ├── transporte.py              ← PRODUCTO: riesgo de hielo en ruta (reporte HTML)
    ├── modelo.py                  ← carga el ensamble y predice desde el GFS crudo
    ├── rutas/                     ← rutas de demostración (CSV lat,lon o GPX)
    ├── salidas/                   ← reportes generados (incluye un ejemplo)
    ├── gfs_forecast.py            ← descarga el GFS de Open-Meteo en el formato del modelo
    └── ejemplo_organizadores.py   ← ejemplo de la organización; NO usa nuestro modelo
```

## 4. Instalación y uso

**1) Entorno** (Python 3.10 o superior):

```bash
python -m venv .venv
source .venv/bin/activate            # Linux/macOS · en Git Bash/Windows: source .venv/Scripts/activate  (CMD: .venv\Scripts\activate)
pip install -r requirements.txt
```

**2) Data oficial.** *No está en el repositorio* (las bases no permiten redistribuirla): hay que bajarla de Kaggle y dejarla en `data/`. Sin ella el notebook falla con `FileNotFoundError: train.npz`. La guía completa, con los comandos para PowerShell y Git Bash, está en [`data/README.md`](data/README.md). Resumen con la API de Kaggle, desde la raíz del repo:

```bash
python -m pip install kaggle
python -m kaggle auth login                                            # abre el navegador; solo la primera vez
python -m kaggle competitions download -c hackathon-ia-pucp-2026 -p data/
python -m zipfile -e data/hackathon-ia-pucp-2026.zip data/            # en PowerShell, usa -p .\data en el comando anterior
```

Sin API, descarga manual: competencia → pestaña **Data** → **Download All**. Debe quedar `data/train.npz`, `data/test.npz`, `data/static.npz` y `data/sample_submission.csv`. Para usar el modelo, el producto solo necesita `data/static.npz`.

**Usar el modelo** (necesita `data/static.npz`):

```python
from app.modelo import cargar_ensamble
ens = cargar_ensamble()            # lee models/*.pt y models/normalizacion.pt
P = ens.predecir(Xw, horas_utc)    # Xw: (N,3,17,13,4) GFS crudo [t-2,t-1,t] · horas_utc: (N,) hora UTC
# P: (N,70,35,4) = RH %, T K, U m/s, V m/s · fila 0 = sur, columna 0 = oeste · tiempos en UTC (Perú = UTC − 5)
```

`Xw` puede salir de `app/gfs_forecast.py` (`get_gfs_forecast` + `make_windows`). Verificado: con los datos de test, `ens.predecir` reproduce el `submission.csv` subido a Kaggle (diferencia máxima 0.0006, el redondeo del CSV).

## 5. Reproducir la submission de Kaggle

**Una sola ejecución** de `train/submission_notebook.ipynb` entrena (o carga) los dos grupos de redes, `stack3` y `stack3_rec` (5 semillas cada uno), guarda sus pesos en `models/` y escribe **`submission.csv`**: el promedio de las 10 redes, que es la submission final de Kaggle (0.46867 en el leaderboard público).

```bash
cd train
jupyter nbconvert --to notebook --execute --inplace submission_notebook.ipynb   # o ábrelo en Jupyter/Kaggle/Colab y ejecuta todo
```

**Ejecución comprobada:** el 8 de diciembre de 2026 a las 19:12 (hora de Perú), en CPU y modo `final`, el notebook cargó los 10 pesos existentes y generó `train/submission.csv` con forma `(646800, 5)`. Se verificó que sus columnas e IDs coinciden en el mismo orden con `data/sample_submission.csv`, que no hay valores no finitos, que RH está entre 0 y 100 % y que T permanece en Kelvin. Esta prueba verifica la generación de la submission con los pesos distribuidos; **no** es un reentrenamiento desde cero.

- **Reutilización de pesos:** `models/` ya incluye los pesos finales. Si las estadísticas de la data coinciden, el notebook los **carga en lugar de reentrenar** y termina en segundos con un `submission.csv` idéntico. Para **reproducir el entrenamiento desde cero** define `REENTRENAR=1` (Git Bash/Linux: `REENTRENAR=1 jupyter nbconvert ...`; PowerShell: `$env:REENTRENAR=1`) o borra los `.pt` de `models/`.
- **Tiempo entrenando:** ~7 min por semilla en CPU (≈ 17 s por época), ~70 min para las 10 redes; mucho menos con GPU.
- **Semillas fijas, pero no determinismo:** `grid_sample` no es determinista en GPU, así que una reejecución puede diferir levemente del score publicado.
- El `submission.csv` se genera con los ids y el orden exactos de `sample_submission.csv`.
- **Este notebook no usa Open-Meteo:** en Kaggle solo se usa la data oficial. El GFS de Open-Meteo se usa solo en el producto (`app/`).
- Para pruebas, `HALFLIFE=0` (solo `stack3`) o `HALFLIFE=45` (solo `stack3_rec`) entrenan un único grupo.

## 6. Solución de problemas

| Error | Causa y solución |
|---|---|
| `FileNotFoundError: train.npz` (o `static.npz`, `sample_submission.csv`) | Falta la data en `data/`. Ver sección 4, paso 2, y `data/README.md`. |
| `kaggle: command not found` | Escribe `python -m kaggle ...` en lugar de `kaggle ...`. |
| `No such file or directory` al pegar un comando con `<...>` | Los `<...>` de las guías se reemplazan y no se escriben. Copia los comandos tal cual. |
| `Expand-Archive: command not found` | Es un comando de PowerShell. En Git Bash usa `unzip` o `python -m zipfile -e`. |
| `ModuleNotFoundError: torch` (u otro) | Activa el entorno e instala: `pip install -r requirements.txt`. |
| `REENTRENAR=1 ...` no se reconoce en Windows | Usa Git Bash/Linux, o en PowerShell `$env:REENTRENAR=1`. |

## 7. Reglas de datos

- **Kaggle:** el modelo se entrenó y predice **solo con la data oficial** de la competencia.
- **Producto:** el GFS actual se obtiene de Open-Meteo con `app/gfs_forecast.py`; usa caché para no exceder el plan gratuito. Ninguna clave de API en el código.

## 8. Página de resultados (GitHub Pages)

`docs/index.html` es una página estática con los resultados del modelo, pensada para que la entienda cualquier persona del área: explorador de mapas (GFS crudo, modelo, WRF y error, con valores al pasar el cursor), métricas por variable, detección de heladas, error por altitud y hora, curvas de entrenamiento, evolución del score en Kaggle, comparativa de arquitecturas con intervalos de confianza y el cambio de estación. Todo es de **validación** (modelos entrenados antes del 16 jun 2024); de la data oficial solo se publican métricas agregadas y un extracto ilustrativo de 4 horas.

**Publicarla:** en GitHub, *Settings → Pages → Source: Deploy from a branch → Branch `main`, carpeta `/docs`*. Quedará en `https://TU_USUARIO.github.io/TU_REPO/`. Para abrirla en local, basta abrir `docs/index.html` en el navegador.

**Regenerarla** (necesita `data/*.npz` y las predicciones de validación de los notebooks de `train/`):

```bash
python docs/generar_docs.py --repo https://github.com/TU_USUARIO/TU_REPO
```

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
