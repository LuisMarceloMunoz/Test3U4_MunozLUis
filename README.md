# Test 3 U4 — Experimento controlado con PyTorch (MLP A vs MLP B vs Euler–Bernoulli)

**Autor:** Luis Muñoz · Unidad 4

Comparación de dos redes MLP que difieren en **una sola característica** (número de neuronas por capa oculta: A = 16, B = 64) para predecir la deflexión en el extremo de vigas en voladizo, bajo el mismo protocolo (datos, partición por viga, semilla, normalización, optimizador, tasa de aprendizaje, profundidad y épocas), contrastadas con la solución analítica de **Euler–Bernoulli**, que se calcula sin usar la etiqueta.

> **Datos:** `datos_experimento_test10.csv`, entregado por el curso para esta tarea.

## Estructura

```
.
├── datos/                     # Datos y material de inicio entregados por el curso
│   ├── datos_experimento_test10.csv
│   ├── inicio_experimento_test10.ipynb   (guía original con TODO)
│   └── README_ESTUDIANTES.md
├── notebooks/
│   └── T10_MunozLuis_experimento.ipynb   (proceso completo, ejecutado, apto para Colab)
├── resultados/
│   ├── metricas.json                     (semilla, hiperparámetros, particiones, métricas, IC, dominio)
│   ├── curvas.png / curvas.pdf           (curvas de aprendizaje, paridad, error vs L/h)
│   ├── predicciones_test.csv             (predicciones y errores por fila de test)
│   └── historial_entrenamiento.csv       (RMSE [mm] train/val por época, A y B)
├── informe/
│   ├── main.tex, main_sections.tex, referencias.bib, curvas.pdf   (fuente LaTeX)
│   └── T10_MunozLuis.pdf                 (informe, 2 páginas)
├── requirements.txt
└── CHECKSUMS.sha256                      (huellas SHA-256 de los archivos)
```

## Cómo reproducir

**Google Colab (recomendado, no requiere instalar nada):**
1. Abrir `notebooks/T10_MunozLuis_experimento.ipynb` en Colab (Archivo → Subir notebook, o desde GitHub).
2. Ejecutar todo (*Entorno de ejecución → Ejecutar todo*). Si el CSV no está en `/content`, la primera celda pide subir `datos_experimento_test10.csv`.
3. Se generan `metricas.json`, `curvas.png`, `curvas.pdf`, `predicciones_test.csv` e `historial_entrenamiento.csv`.

**Local:** `pip install -r requirements.txt` y ejecutar el notebook desde `notebooks/` (lee `../datos/datos_experimento_test10.csv`).

**Informe:** en `informe/`: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (renombrar `main.pdf` a `T10_MunozLuis.pdf`).

## Protocolo

| Elemento | Valor |
|---|---|
| Semilla global | `2026` (random, NumPy, PyTorch); sensibilidad con 2026–2030 (solo validation) |
| Partición por `beam_id` | `np.random.default_rng(2026).permutation` → 12 / 4 / 4 vigas |
| train | V026, V027, V028, V032, V034, V035, V037, V038, V039, V040, V041, V044 (60 filas) |
| validation | V029, V031, V042, V043 (20 filas) |
| test | V030, V033, V036, V045 (20 filas) — consultado una sola vez |
| Entradas / objetivo | `L_m, b_m, h_m, E_Pa, P_N` (SI) / `delta_mm` [mm] (ν = 0.2 constante, excluida) |
| Preprocesamiento | z-score de entradas y objetivo con estadísticos de train |
| Común A y B | 2 capas ocultas ReLU, MSE, Adam lr = 1e-3, full-batch, 3000 épocas, sin weight decay |
| **Variable modificada** | ancho: **A = 16** (385 parámetros), **B = 64** (4609 parámetros) |
| Selección | época con menor RMSE de validation (A: 1448, B: 199) y modelo con menor RMSE de validation → **A** |
| Baseline | δ_EB = P L³ / (3 E I), I = b h³ / 12 (no usa la etiqueta) |

## Resultados (mm)

| Modelo | MAE train | RMSE train | MAE val | RMSE val | MAE test | RMSE test | IC 95 % MAE test |
|---|---|---|---|---|---|---|---|
| MLP A (16, seleccionado) | 0.0035 | 0.0060 | 0.128 | 0.224 | 1.800 | 3.239 | [0.17, 4.51] |
| MLP B (64) | 0.0084 | 0.0123 | 0.225 | 0.301 | 1.935 | 3.469 | [0.12, 4.83] |
| Euler–Bernoulli | 0.0162 | 0.0185 | 0.018 | 0.021 | 0.037 | 0.054 | [0.020, 0.064] |

- Sensibilidad a la semilla (RMSE de validation, 5 semillas): A = 0.279 ± 0.052 mm, B = 0.276 ± 0.060 mm, así que la diferencia A–B no es robusta.
- **Caso 1 (V045-C05):** L/h = 10.6, δ = 12.87 mm, fuera del rango de train; la MLP A predice 3.55 mm (−9.32 mm, −72 %). Es un fallo de extrapolación; EB yerra −1.3 %.
- **Caso 2 (V036-C05):** viga corta (L/h = 3.81); EB subestima −5.8 % por omitir la deformación por cortante (δ_s/δ_EB ≈ 0.72 (h/L)²); la MLP A yerra −50 %.
- **Dominio de validez (train):** L ∈ [2.31, 4.73] m, b ∈ [0.256, 0.449] m, h ∈ [0.475, 0.760] m, E ∈ [27.3, 36.9] GPa, P ∈ [3.39, 23.7] kN, L/h ∈ [3.5, 7.7]; voladizo con carga puntual en el extremo, sección rectangular, elástico lineal, ν = 0.2, pequeños desplazamientos.

## Entorno de ejecución usado

Python 3.13.18, PyTorch 2.15.0 (CPU, 1 hilo, algoritmos deterministas), NumPy 2.5.3, pandas 3.0.5, matplotlib (ver `metricas.json → versiones`). Con otras versiones (p. ej. las de Colab) los valores pueden diferir en los últimos decimales.

## Uso de IA

Se usó un asistente generativo (Claude, Anthropic) para redactar código y borradores del texto. Todos los valores numéricos provienen de la ejecución del notebook y se verificaron contra `metricas.json`; la IA no se usó como fuente de validación de resultados.

## Referencias

Ver `informe/referencias.bib` (PyTorch, scikit-learn *Common pitfalls*, Adam, Timoshenko & Gere, Cowper, Goodfellow et al.).
