# Benchmarking de Convolución 1D

Proyecto de ejemplo para el curso **Matemáticas IV** del Departamento Académico de Sistemas Computacionales (DASC), Universidad Autónoma de Baja California Sur.

Implementa y compara la convolución directa O(N²) contra la convolución vía FFT O(N log N), validando experimentalmente el Teorema de la Convolución. La FFT se implementa desde cero (Cooley-Tukey radix-2); no se permite usar `numpy.fft`.

## Estructura

```
signals.py          # Generador de señales de prueba
conv_direct.py      # Convolución directa con bucles
fft_manual.py       # FFT e IFFT manuales (Cooley-Tukey)
conv_fft.py         # Convolución vía FFT
test_unit.py        # Pruebas unitarias
test_regression.py  # Pruebas de regresión
benchmark.py        # Experimento principal
plotBench.py        # Visualización de resultados
conv1d_intro.py     # Versión monolítica de referencia (contraste pedagógico)
```

Consultar `EspeciC.md` para la especificación completa y `PlanC.md` para el plan de desarrollo por etapas.

## Instalación

```bash
pip install numpy matplotlib
```

## Uso

Ejecutar en orden:

```bash
# 1. Pruebas unitarias
python test_unit.py

# 2. Guardar baseline de regresión
python test_regression.py --save

# 3. Verificar regresión
python test_regression.py --check

# 4. Benchmark (ejecuta las pruebas unitarias como gate automáticamente)
python benchmark.py

# 5. Gráficas
python plotBench.py
```

Los archivos generados (`resultados.json`, `baseline.json`, `benchmark_conv1d.png`) están excluidos del repositorio; cada quien los produce al correr el proyecto.

## Licencia

MIT — libre para uso académico y personal.
