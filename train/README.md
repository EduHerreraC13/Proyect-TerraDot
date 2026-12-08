# train/

| Notebook | Para qué sirve |
|---|---|
| **`submission_notebook.ipynb`** | **Entregable.** Entrena el modelo con la data oficial, guarda pesos y normalización en `models/` y genera el `submission.csv`. Ver README principal, sección 5. |
| `starter_notebook.ipynb` | Baseline original de la organización (referencia; score público 0.42782 sin cambios). |
| `comparacion_cnn_vs_convlstm.ipynb` | Comparativa con la misma receta: CNN (`stack3`), CNN viendo solo la hora t (`solo_t`) y ConvLSTM, con 3 semillas y bootstrap por días. |
| `experimentos_mejora.ipynb` | Dos ideas: 5 horas de entrada (`stack5`) y peso reciente (`stack3_rec`). |
| `experimentos_hiperparametros.ipynb` | 50 épocas y tasa de aprendizaje menor, más el chequeo de combinar `stack3` con `stack3_rec`. |

Los tres últimos son **evidencia del proceso**, no parte de la submission. Los dos `experimentos_*` leen archivos de predicciones de validación (`resultados/*_val.npy`, `exp_resultados/*_val.npy`) que no están en el repositorio por su tamaño: se regeneran ejecutando antes la comparativa y luego `experimentos_mejora`.

**Validación (todas las comparativas):** entrenar con datos anteriores al 16 jun 2024 y validar del 16 al 30 jun, solo en las horas 00, 03, … 21 UTC como el test. Cada score se reporta de dos formas: *propia* (RMSE dividido por el de la climatología de la validación) y *oficial* (dividido por las constantes de la competencia). Los intervalos de confianza vienen de un bootstrap por días.

**Resultados principales** (ensamble de 3 semillas, validación 16–30 jun, score propia):

| Variante | Score | Lectura |
|---|---|---|
| `stack3` (modelo base) | 0.3480 | referencia |
| `solo_t` (sin contexto temporal) | 0.3373 | peor: el contexto temporal aporta (+0.0091, IC95 [+0.0052, +0.0132]) |
| `convlstm` | 0.3305 | peor que el CNN (−0.0140, IC95 [−0.0176, −0.0105]) |
| `stack5` (5 horas de entrada) | 0.3493 | sin diferencia demostrable |
| `stack3_rec` (peso reciente) | 0.3525 | sin diferencia demostrable (+0.0031) |
| `ep50` (50 épocas) | 0.3556 | sin diferencia demostrable (+0.0066, IC95 [−0.0007, +0.0137]) |
| `lr1e-3` | 0.3329 | peor (−0.0127) |
| `stack3` + `stack3_rec` (6 redes) | 0.3546 | mejor que 3 `stack3` (+0.0052), en parte por tener más redes |
