# docs/

Página de resultados del proyecto (GitHub Pages). `index.html` es autocontenida: no necesita servidor ni internet.

- `plantilla.html` + `generar_docs.py` → generan `index.html` con los datos reales (ver el README principal, sección 8).
- `ejemplo_reporte_demo.html` → reporte de ejemplo del producto de riesgo de hielo en ruta.
- `generar_docs.py` lee `train/resultados`, `train/exp_resultados` y `train/exp2_resultados` (predicciones de validación que escriben los notebooks de comparación); esas carpetas no se versionan por su tamaño.
