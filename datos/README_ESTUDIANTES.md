# Test 10 — Experimento controlado con PyTorch

Archivo inicial: `inicio_experimento_test10.ipynb` (contiene TODO, no una solución). Dataset de 20 vigas, cinco cargas cada una. Si el rango es muy acotado, explique la incertidumbre de las métricas.

**Tarea:** (i) entrenar MLP A y MLP B, cambiando solo una característica; (ii) conservar las mismas particiones por viga, semilla, preprocesamiento y presupuesto; (iii) contrastar con Euler--Bernoulli; (iv) reportar error MAE/RMSE en mm, curvas y dos errores extremos; (v) justificar una decisión basada en validation y evaluar una sola vez en test.

Entregar un informe LaTeX de máximo dos páginas, `T10_ApellidoNombre.pdf`, y ZIP con notebook ejecutable, CSV, figura y `metricas.json`. El cuestionario se responde individualmente en Moodle.

No se exige superar el baseline; se evalúa diseño experimental y explicación física del error.
