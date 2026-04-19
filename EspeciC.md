# Especificación: Benchmarking de Convolución 1D
## Convolución Directa vs. FFT Manual

**Versión:** 1.0  
**Curso:** Transformada de Fourier — Ingeniería en Sistemas Computacionales, 4.º semestre  
**Lenguaje:** Python 3  

---

## 1. Propósito

Validar experimentalmente el **Teorema de la Convolución** y medir la diferencia de
costo computacional entre la convolución directa O(N²) y la convolución vía FFT O(N log N),
implementando ambos algoritmos desde cero.

El proyecto funciona además como **modelo de proceso** para el trabajo posterior de
convolución 2D: misma estructura de módulos, mismas fases, mismo esquema de pruebas.

---

## 2. Estructura de archivos en orden de uso

```
conv1d/
├── signals.py         # Generador de señales de prueba
├── conv_direct.py     # Convolución directa con bucles
├── fft_manual.py      # FFT y IFFT manuales (Cooley-Tukey radix-2)
├── conv_fft.py        # Convolución vía FFT (usa fft_manual)
├── test_unit.py       # Pruebas unitarias
├── test_regression.py # Pruebas de regresión (guardan baseline en JSON)
├── benchmark.py       # Experimento principal
└── plot_results.py    # Visualización de resultados
```

No se permite alterar esta estructura sin acordarlo explícitamente.

---

## 3. Restricciones de implementación

| Elemento | Permitido | Prohibido |
|---|---|---|
| Arrays y álgebra | `numpy` (ndarray, operaciones básicas) | — |
| FFT | Implementación propia en `fft_manual.py` | `numpy.fft`, `scipy.fft`, `fftpack`, FFTW |
| Gráficas | `matplotlib` | — |
| Tiempo | `time.perf_counter` | — |
| Bucles en convolución directa | `for` explícitos en Python | Cualquier forma de convolución vectorizada |
| Operaciones en dominio frecuencial | Multiplicación `numpy` elemento a elemento | — |

**Tipo de datos:** `numpy.complex128` en todo el proyecto. Las señales de entrada
son reales pero se almacenan como `complex128` desde el generador para uniformidad.

---

## 4. Módulo `signals.py`

### 4.1 Función única exportada

```python
def generate(kind: str, N: int, **kwargs) -> np.ndarray:
```

Retorna un array `complex128` de longitud exactamente `N`.

### 4.2 Tipos de señal (`kind`)

| `kind` | Descripción | Parámetros extra (`kwargs`) |
|---|---|---|
| `"noise"` | Ruido blanco uniforme en [−1, 1] | `seed` (int, opcional) |
| `"sine"` | Sinusoide pura | `freq` (Hz), `fs` (Hz) |
| `"delta"` | Impulso unitario en n=0 | — |
| `"constant"` | Señal constante igual a 1.0 | — |
| `"gaussian"` | Gaussiana centrada en N//2 | `sigma` (desviación estándar) |

### 4.3 Restricciones

- `N` debe ser potencia de 2. Si no lo es, la función lanza `ValueError` con
  el mensaje `"N debe ser potencia de 2, se recibió N={N}"`.
- Ninguna función en el proyecto llama a `generate` con un `N` que no sea potencia de 2.

---

## 5. Módulo `conv_direct.py`

### 5.1 Función exportada

```python
def convolve_direct(x: np.ndarray, h: np.ndarray) -> np.ndarray:
```

### 5.2 Definición implementada

Convolución lineal completa:

$$y[n] = \sum_{k=0}^{N_x - 1} x[k] \cdot h[n - k], \quad n = 0, \ldots, N_x + N_h - 2$$

donde `h[n−k] = 0` para `n−k < 0` o `n−k ≥ Nh`.

### 5.3 Implementación

- Dos bucles `for` anidados en Python puro. Ninguna llamada a funciones de
  convolución de NumPy o SciPy.
- La longitud del resultado es `len(x) + len(h) - 1`.
- Retorna `np.ndarray` de tipo `complex128`.

---

## 6. Módulo `fft_manual.py`

### 6.1 Algoritmo

FFT de Cooley-Tukey **radix-2 recursiva** (decimación en tiempo, DIT).

Condición de entrada: longitud de la señal debe ser potencia de 2.
Si no se cumple, lanzar `ValueError`.

### 6.2 Funciones exportadas

```python
def fft(x: np.ndarray) -> np.ndarray:
def ifft(X: np.ndarray) -> np.ndarray:
```

### 6.3 Recursión

```
fft(x):
    N = len(x)
    si N == 1: retornar x
    x_par  = fft(x[0::2])          # mitad par
    x_impar = fft(x[1::2])         # mitad impar
    factores = exp(-2πj·k/N), k = 0..N/2-1
    retornar concatenar(x_par + factores·x_impar,
                        x_par - factores·x_impar)
```

### 6.4 IFFT

Implementar como:

$$x[n] = \frac{1}{N} \overline{\text{FFT}(\bar{X})}$$

donde la barra indica conjugado complejo. Esto reutiliza el código de `fft` sin
duplicar lógica.

### 6.5 Lo que **no** se implementa aquí

Zero-padding, ventanas, o cualquier procesamiento de señal. Este módulo solo
computa la DFT/IDFT de un array dado.

---

## 7. Módulo `conv_fft.py`

### 7.1 Función exportada

```python
def convolve_fft(x: np.ndarray, h: np.ndarray) -> np.ndarray:
```

### 7.2 Algoritmo

1. Calcular la longitud de la convolución lineal: `L = len(x) + len(h) - 1`
2. Encontrar la siguiente potencia de 2 mayor o igual a `L`: `M = 2^⌈log₂(L)⌉`
3. Aplicar zero-padding: `x_p = zeros(M)`, copiar `x`; igual para `h_p`
4. `X = fft(x_p)`, `H = fft(h_p)`
5. `Y = X * H` (multiplicación elemento a elemento con NumPy)
6. `y_full = ifft(Y)`
7. Retornar `y_full[:L]` (truncar al largo correcto)

### 7.3 Importaciones

Solo importa de `fft_manual` y `numpy`. No llama a ninguna FFT externa.

---

## 8. Pruebas unitarias — `test_unit.py`

Ejecutar con `python test_unit.py`. Cada caso imprime `PASS` o `FAIL` con
detalle del error. No se usa `unittest` ni `pytest` (el grupo no los conoce aún).

### 8.1 Tolerancia global

```python
TOL = 1e-10
```

Un resultado es correcto si `max(|resultado - esperado|) < TOL`.

### 8.2 Casos obligatorios para `fft_manual`

| ID | Señal | Verificación |
|---|---|---|
| U-F1 | `delta` N=8 | `FFT(delta) = [1, 1, 1, ..., 1]` (todos los bins = 1) |
| U-F2 | `constant` (todos 1.0) N=8 | Único bin distinto de cero es el DC (bin 0 = N) |
| U-F3 | `sine` freq=1, fs=8, N=8 | Bin 1 tiene la mayor magnitud |
| U-F4 | Redondeo: `ifft(fft(x)) ≈ x` | Para `noise` N=64, `seed=0` |

### 8.3 Casos obligatorios para `convolve_direct`

| ID | Señal x | Kernel h | Verificación |
|---|---|---|---|
| U-D1 | `noise` N=8 | `delta` N=8 | `resultado ≈ x` (primeros 8 elementos) |
| U-D2 | `[1,2,3,0,...,0]` | `[1,0,...,0]` | `resultado = [1,2,3,0,...,0]` |
| U-D3 | `[1,2,3,0,...,0]` | `[1,1,0,...,0]` | `resultado = [1,3,5,3,0,...,0]` |

Los arrays de U-D2 y U-D3 se construyen manualmente dentro del test, como
`complex128`, con padding de ceros hasta N=8.

### 8.4 Casos obligatorios para `convolve_fft`

| ID | Verificación |
|---|---|
| U-C1 | `convolve_fft(x, delta) ≈ x` para `noise` N=32, `seed=1` |
| U-C2 | `convolve_fft(x, h) ≈ convolve_direct(x, h)` para `noise` N=16, `seed=2`, kernel N=16, `seed=3` |

### 8.5 Gate: el benchmark no puede ejecutarse si algún test falla

`benchmark.py` llama a `test_unit.py` como subproceso al inicio. Si retorna
código distinto de 0, aborta con el mensaje:

```
ERROR: pruebas unitarias fallidas. Corregir antes de ejecutar el benchmark.
```

---

## 9. Pruebas de regresión — `test_regression.py`

### 9.1 Propósito

Detectar que ninguna modificación posterior rompe los resultados ya validados.
A diferencia de las pruebas unitarias (que verifican corrección matemática),
estas verifican **estabilidad numérica entre versiones**.

### 9.2 Modo de operación

El script tiene dos modos:

```bash
python test_regression.py --save    # Genera baseline.json con los valores actuales
python test_regression.py --check   # Compara contra baseline.json
```

Si `baseline.json` no existe al hacer `--check`, aborta con mensaje explicativo.

### 9.3 Datos guardados en `baseline.json`

Para cada combinación `(método, N, seed)`:
- Primeros 8 coeficientes del resultado (parte real e imaginaria)
- Norma L2 del resultado completo

Combinaciones fijas:

| método | N | seed_x | seed_h |
|---|---|---|---|
| direct | 64 | 10 | 20 |
| direct | 256 | 10 | 20 |
| fft | 64 | 10 | 20 |
| fft | 256 | 10 | 20 |

### 9.4 Tolerancia de regresión

`1e-12` (más estricta que las unitarias, porque aquí comparamos salidas idénticas).

---

## 10. Módulo `benchmark.py`

### 10.1 Parámetros del experimento

```python
TAMANIOS = [2**k for k in range(6, 14)]   # 64, 128, 256, ..., 8192
REPETICIONES = 5                           # promedio de 5 mediciones por tamaño
SEED_BASE = 42
```

### 10.2 Proceso por cada tamaño N

1. Generar `x = generate("noise", N, seed=SEED_BASE)` y
   `h = generate("noise", N, seed=SEED_BASE+1)`
2. Para `convolve_direct`: repetir `REPETICIONES` veces, medir con
   `time.perf_counter()` antes y después de la llamada (solo la llamada,
   no la generación de señales). Guardar el promedio.
3. Ídem para `convolve_fft`.
4. Calcular `error = max(|convolve_direct(x,h) - convolve_fft(x,h)|)` una sola vez.

### 10.3 Salida en consola

Tabla con formato fijo:

```
N       Directa (s)   FFT (s)       Error (máx)
------  ------------  ------------  -----------
64      0.000123      0.001456      3.45e-14
128     0.000512      0.002341      4.12e-14
...
```

### 10.4 Salida en archivo

Guardar en `resultados.json`:

```json
{
  "parametros": { "repeticiones": 5, "seed_base": 42 },
  "datos": [
    { "N": 64, "t_directa": 0.000123, "t_fft": 0.001456, "error_max": 3.45e-14 },
    ...
  ]
}
```

---

## 11. Módulo `plot_results.py`

Lee `resultados.json` y genera tres gráficas en un solo `figure` con tres `axes`.

### 11.1 Gráfica 1 — Tiempo en escala lineal

- Eje X: N (lineal)
- Eje Y: tiempo en segundos (lineal)
- Dos curvas: directa (color azul) y FFT (color naranja)
- Título: "Tiempo de ejecución vs. tamaño de señal"

### 11.2 Gráfica 2 — Tiempo en escala log-log

- Mismos datos, ambos ejes logarítmicos
- Añadir líneas de referencia teóricas:
  - `c₁ · N²` ajustada a la curva directa (regresión en log-log)
  - `c₂ · N·log₂(N)` ajustada a la curva FFT
- Título: "Escala log-log — verificación de complejidad"

### 11.3 Gráfica 3 — Error numérico

- Eje X: N (logarítmico)
- Eje Y: error máximo absoluto (logarítmico)
- Una curva con marcadores cuadrados, color verde
- Título: "Error numérico máximo entre métodos"

### 11.4 Archivo de salida

Guardar como `benchmark_conv1d.png`, resolución 150 dpi.

---

## 12. Criterios de aceptación

El proyecto se considera completo cuando se cumplen **todos** los siguientes:

| Criterio | Verificación |
|---|---|
| `test_unit.py` termina sin ningún `FAIL` | Ejecución directa |
| `test_regression.py --check` pasa | Comparación contra baseline guardado |
| El benchmark produce `resultados.json` con los 8 tamaños | Revisión del archivo |
| La gráfica log-log muestra pendiente ≈ 2 para la directa | Inspección visual |
| La gráfica log-log muestra pendiente ≈ 1 para la FFT (a grandes N) | Inspección visual |
| El error máximo es siempre `< 1e-10` en todos los tamaños | Columna en tabla de consola |

---

## 13. Entregables

1. Directorio `conv1d/` completo con todos los módulos.
2. Archivos generados: `resultados.json` y `benchmark_conv1d.png`.
3. Archivo `baseline.json` generado con `--save`.
4. Reporte técnico (PDF o Markdown) que incluya:
   - Explicación del zero-padding y por qué es necesario para la convolución lineal.
   - Lectura de la gráfica log-log: ¿a partir de qué N la FFT supera a la directa?
   - Análisis del error numérico: origen, magnitud esperada, comportamiento con N.

---

## 14. Extensibilidad hacia 2D

El diseño de módulos facilita la extensión:

- `signals.py` → añadir parámetro `shape=(M, N)` para señales 2D.
- `fft_manual.py` → `fft2` se implementa aplicando `fft` por filas y luego por columnas.
- `conv_direct.py` → cuatro bucles anidados para la convolución 2D completa.
- `benchmark.py` → cambiar `TAMANIOS` a pares `(M, N)`.

La estructura de módulos y el esquema de pruebas se reutilizan sin cambios.
