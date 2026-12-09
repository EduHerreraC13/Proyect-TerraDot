# Reporte del producto · TerraDot

**Equipo:** Terradot
**Integrantes:** Herrera Chirinos Ayrton Eduardo, Martinez Colmenares Victor Jeremy, Malaver Cataño Raul Fabrizio
**Producto:** Se ejecuta en local; instrucciones en [README.md](README.md).
**Video pitch:** [Ver en YouTube](https://www.youtube.com/watch?v=GLo7AMLqEhg).

---

## 1. ¿Qué modelo o arquitectura usaron?

CNN encoder–decoder de downscaling, con el relieve como pista. **Entradas:** 3 horas seguidas del GFS (t−2, t−1, t; 12 canales de 17×13), la hora del día (seno y coseno) y el DEM. Un encoder de dos convoluciones opera a resolución GFS; sus mapas se interpolan a la grilla de 3 km (70×35) con `grid_sample`, se concatenan con el DEM normalizado y 8 mapas estáticos aprendidos, y un decoder de dos convoluciones 3×3 más una 1×1 predice RH, T, U y V. **Salida:** la anomalía normalizada respecto a la climatología horaria. **Pérdida:** MSE. **Entrenamiento:** AdamW (lr 2e-3, decaimiento de pesos 1e-4), OneCycle, lote 32, 25 épocas.

**Modelo final = ensamble de 10 redes:** 5 semillas con entrenamiento estándar (`stack3`) y 5 con más peso a las muestras recientes (`stack3_rec`, vida media de 45 días), todas entrenadas con todo el train y solo con la data oficial.

| | |
|---|---|
| Arquitectura | CNN encoder–decoder con relieve; ensamble de 10 redes |
| Parámetros / tamaño de los pesos | 143,956 por red (~0.6 MB); las 10 redes más la normalización suman ~7 MB |
| Score en el leaderboard público | 0.46867 (ensamble de 10) · 0.46657 (solo `stack3_rec`) · 0.46491 (solo `stack3`) · 0.42782 (starter sin cambios) |
| Score en tu validación local | Ensamble de 3 semillas `stack3`: 0.3480 (RMSE dividido por el de la climatología de la validación) y 0.4492 (dividido por las constantes oficiales). Una sola semilla: 0.3328 ± 0.0032 |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~1.1 s con las 10 redes, medido en 1 hilo de CPU (entorno de pruebas; volver a medir en tu equipo) |

**Validación.** Entrenar con datos anteriores al 16 jun 2024 y validar del 16 al 30 jun, solo en las horas 00, 03, … 21 UTC como el test. Nunca un split aleatorio.

**Qué probamos** (misma receta, 3 semillas, bootstrap por días; detalle en `train/README.md`):
- Un ConvLSTM sobre las 3 horas rindió peor que el CNN (−0.0140, IC95 [−0.0176, −0.0105]).
- Ver solo la hora t rindió peor que apilar 3 horas (el contexto temporal aporta +0.0091).
- 5 horas de entrada, 50 épocas y peso reciente: sin diferencia demostrable en validación. Se adoptó el peso reciente por ser gratuito para el producto y dar menor variación entre semillas.
- Una tasa de aprendizaje menor (1e-3) empeoró el resultado.
- Lo que más subió el score fue entrenar con todo el train, incluidas las dos últimas semanas de junio, y promediar semillas (0.43828 → 0.46491 → 0.46867 en el público).

## 2. ¿Para quién es y qué problema le resuelve?

El usuario es el **jefe de despacho de una empresa de transporte de carga** que opera en el Callejón de Huaylas y rutas de altura cercanas. Cada día decide a qué hora salen los camiones y en qué tramos prever cadenas, retrasar la salida o ir en convoy, porque el hielo en la vía puede paralizar la operación y generar pérdidas. Suponemos que hoy se apoya en un pronóstico general de la ciudad o en su experiencia, que no distingue un valle de una puna; es un supuesto del equipo, **no validado con un operador real**.

## 3. ¿Cuál es la propuesta de valor del producto?

Ver, tramo por tramo y hora por hora, dónde y cuándo hay riesgo de hielo a lo largo de **su** ruta, y elegir la hora de salida con menos riesgo. La mejora viene del modelo de 3 km: en la validación de la competencia (16–30 jun 2024, helada = T < 0 °C), el modelo detecta el 52 % de las heladas y acierta el 86 % de sus alertas, frente al 26 % y 22 % del GFS crudo de 27 km; el error de temperatura baja de 3.67 K a 0.95 K. No cuantificamos ahorros en dinero porque no tenemos datos reales de costos; el costo por hora de paralización queda no cuantificado.

## 4. ¿Por qué tu producto es diferente a algo usual?

No es un mapa ni una app de clima: toma la **ruta del cliente** (CSV o GPX) y la convierte en una decisión. Calcula el nivel de riesgo por tramo y hora, recomienda la **hora de salida considerando el avance del camión** (su velocidad), compara explícitamente con el GFS crudo y es honesto con sus límites: marca como “fuera de cobertura” lo que el modelo no cubre en lugar de extrapolar. Genera un reporte imprimible para despacho.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. `app/gfs_forecast.py` descarga el GFS actual de Open-Meteo (con caché y respaldo en la última descarga si la API falla) y arma ventanas de 3 horas.
2. `app/modelo.py` pasa esas ventanas por el **ensamble de 10 redes** (los mismos pesos de la submission de Kaggle) y produce mapas de 70×35 celdas de 3 km de RH, T, U y V.
3. `app/transporte.py` toma puntos de la ruta cada 2 km, lee la celda de 3 km más cercana (temperatura y humedad) y asigna un nivel por tramo y hora: ALTO si T ≤ 0 °C; MEDIO si T ≤ 3 °C con RH ≥ 70 %; BAJO en otro caso.
4. Con la velocidad del camión estima en qué hora llegaría a cada tramo y calcula, para cada hora de salida, el peor nivel del trayecto completo. Todo se vuelca en un reporte HTML.

No usa LLM ni otras fuentes de datos: el valor depende de la salida del modelo (sin él, el producto no distingue los tramos de puna del valle).

## 6. Limitaciones y próximos pasos

**Del modelo (medidas):**
- **Cambio de estación.** Se entrenó con febrero a junio de 2024. En la validación de fines de junio el error de la climatología en RH fue 17.2, y en el test oficial es 25.4: el régimen de humedad cambia entre meses. Usarlo en otra época del año (por ejemplo la temporada húmeda) no está validado.
- **El viento es la variable menos fiable.** Razón RMSE modelo / RMSE climatología en validación (menor es mejor): T 0.47, RH 0.57, U 0.75, V 0.82. Por eso el producto se apoya en T y RH.
- **Horizonte del pronóstico.** El producto puede pedir hasta 16 días de GFS; el modelo se entrenó con pronósticos horarios de Open-Meteo, y esperamos (sin haberlo medido) que la confiabilidad caiga con el horizonte.
- **Reproducibilidad.** Reentrenar en GPU puede dar scores levemente distintos, por la no determinismo de `grid_sample`.

**Del producto:**
- **Aire, no pavimento.** El modelo estima la temperatura del aire a 2 m; la del pavimento puede ser distinta. Los umbrales son una hipótesis de trabajo, **sin validar contra registros reales de hielo en carretera**.
- **Celdas de 3 km.** Son promedios: pueden suavizar extremos puntuales. En el periodo de test (julio de 2024), la ruta de demostración de puna casi no baja de 0 °C en esas celdas (5 de 792 horas), aunque baja de 3 °C en 271.
- **Sin lluvia, nieve ni niebla**; cobertura solo dentro de la grilla del modelo.
- **Las rutas incluidas son líneas rectas de demostración** con coordenadas aproximadas, no el trazo real de la carretera. La altitud mostrada es el promedio de las celdas, no la cota exacta.

**Próximos pasos:** usar los trazos reales de las carreteras (OpenStreetMap), ajustar los umbrales con un operador y con registros de hielo, sumar la precipitación del GFS, enviar alertas por mensajería y probar el modelo en otras épocas del año.
