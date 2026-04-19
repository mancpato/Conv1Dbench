# Plan de Desarrollo: Benchmarking Convolución 1D

Referencia: `SPEC_conv1d.md`. Cada etapa produce un hito verificable antes de
continuar con la siguiente. **No se avanza si el hito no pasa.**

---

## Etapa 1 — `signals.py`

**Objetivo:** tener datos controlados antes de escribir ningún algoritmo.

### Qué implementar

Función `generate(kind, N, **kwargs) → np.ndarray (complex128)`.
Cinco tipos: `"noise"`, `"sine"`, `"delta"`, `"constant"`, `"gaussian"`.
Ver SPEC §4 para parámetros de cada uno.

### Puntos críticos

- Verificar al inicio de la función que `N` es potencia de 2:
  ```python
  if N == 0 or (N & (N - 1)) != 0:
      raise ValueError(f"N debe ser potencia de 2, se recibió N={N}")
  ```
- Retornar siempre `array.astype(np.complex128)`, aunque la señal sea real.
  Esto evita errores de tipo en etapas posteriores.

### Hito

Ejecutar en consola y verificar visualmente:

```python
from signals import generate
import numpy as np

d = generate("delta", 8)
print(d)
# esperado: [1+0j, 0+0j, 0+0j, 0+0j, 0+0j, 0+0j, 0+0j, 0+0j]

n = generate("noise", 16, seed=42)
print(n.dtype, n.shape)
# esperado: complex128  (16,)
```

## Etapa 2 — `conv_direct.py`

**Objetivo:** establecer la línea base matemática con la que se comparará todo.

### Qué implementar

Función `convolve_direct(x, h) → np.ndarray (complex128)`.
Longitud del resultado: `L = len(x) + len(h) - 1`.

### Esqueleto guía

```python
def convolve_direct(x, h):
    Nx, Nh = len(x), len(h)
    L = Nx + Nh - 1
    y = np.zeros(L, dtype=np.complex128)
    for n in range(L):
        for k in range(Nx):
            if 0 <= n - k < Nh:
                y[n] += x[k] * h[n - k]
    return y
```

### Puntos críticos

- La condición `0 <= n-k < Nh` es el borde. Sin ella se accede fuera del arreglo.
- No llamar a `np.convolve` ni a ninguna función de convolución. Solo bucles.

### Hito

```python
from signals import generate
from conv_direct import convolve_direct

x = generate("delta", 8)
h = generate("noise", 8, seed=0)
y = convolve_direct(x, h)
print(y[:8])
# esperado: los primeros 8 valores == h (convolución con delta es identidad)
```

## Etapa 3 — `fft_manual.py`

**Objetivo:** construir el motor que reemplaza la DFT naïve O(N²).

### Qué implementar

Dos funciones: `fft(x)` e `ifft(X)`.  
Algoritmo: Cooley-Tukey radix-2 recursivo (decimación en tiempo).

### Esqueleto guía

```python
import numpy as np

def fft(x):
    N = len(x)
    if N == 1:
        return x.astype(np.complex128)
    if N == 0 or (N & (N - 1)) != 0:
        raise ValueError(f"N debe ser potencia de 2, se recibió N={N}")
    par   = fft(x[0::2])
    impar = fft(x[1::2])
    k = np.arange(N // 2)
    W = np.exp(-2j * np.pi * k / N)   # factores de giro
    return np.concatenate([par + W * impar,
                           par - W * impar])

def ifft(X):
    N = len(X)
    return np.conj(fft(np.conj(X))) / N
```

### Puntos críticos

- Los factores de giro `W` sí se pueden calcular con `np.exp` (es operación
  matemática elemental, no una FFT de librería).
- La `ifft` por conjugación reutiliza `fft` sin duplicar lógica. Verificar que
  el resultado tenga parte imaginaria ≈ 0 para señales reales de entrada.
- La profundidad de recursión para N=8192 es 13 niveles: Python lo maneja sin problema.

### Hito (prueba de redondeo)

```python
from signals import generate
from fft_manual import fft, ifft

x = generate("noise", 64, seed=0)
error = np.max(np.abs(ifft(fft(x)) - x))
print(f"Error de redondeo: {error:.2e}")
# esperado: < 1e-12
```

Si el error es grande (> 1e-6), revisar el conjugado en `ifft` o la división por N.

## Etapa 4 — `conv_fft.py`

**Objetivo:** aplicar el Teorema de la Convolución con zero-padding correcto.

### Qué implementar

Función `convolve_fft(x, h) → np.ndarray (complex128)`.

### Algoritmo paso a paso

```python
from fft_manual import fft, ifft
import numpy as np

def convolve_fft(x, h):
    L = len(x) + len(h) - 1          # longitud de la convolución lineal

    # siguiente potencia de 2 >= L
    M = 1
    while M < L:
        M <<= 1

    # zero-padding
    x_p = np.zeros(M, dtype=np.complex128); x_p[:len(x)] = x
    h_p = np.zeros(M, dtype=np.complex128); h_p[:len(h)] = h

    Y = fft(x_p) * fft(h_p)          # producto punto a punto (NumPy, permitido)
    y = ifft(Y)
    return y[:L]                       # truncar al largo correcto
```

### Puntos críticos

- Si se omite el zero-padding o se usa `M = L` directamente sin ajustar a
  potencia de 2, la `fft` lanzará `ValueError`. Es intencional.
- El truncado `y[:L]` es obligatorio: los elementos `y[L:]` son artefactos
  de la convolución circular sobre el padding.

### Hito

```python
from signals import generate
from conv_direct import convolve_direct
from conv_fft import convolve_fft

x = generate("noise", 32, seed=5)
h = generate("noise", 32, seed=6)
yd = convolve_direct(x, h)
yf = convolve_fft(x, h)
error = np.max(np.abs(yd - yf))
print(f"Error entre métodos: {error:.2e}")
# esperado: < 1e-10
```

## Etapa 5 — `test_unit.py` y `test_regression.py`

**Objetivo:** convertir los hitos anteriores en controles automáticos permanentes.

### Estructura de `test_unit.py`

Cada caso es una función que retorna `True/False`.
Un runner final imprime el resumen:

```python
TOL = 1e-10

def run(nombre, resultado):
    estado = "PASS" if resultado else "FAIL"
    print(f"  [{estado}] {nombre}")
    return resultado

def test_U_F1():
    # FFT de delta debe ser [1, 1, ..., 1]
    x = generate("delta", 8)
    X = fft(x)
    return run("U-F1: FFT(delta) = vector de unos",
               np.max(np.abs(X - 1.0)) < TOL)

# ... resto de casos según SPEC §8

if __name__ == "__main__":
    tests = [test_U_F1, test_U_F2, test_U_F3, test_U_F4,
             test_U_D1, test_U_D2, test_U_D3,
             test_U_C1, test_U_C2]
    resultados = [t() for t in tests]
    total = len(tests)
    pasados = sum(resultados)
    print(f"\n{pasados}/{total} pruebas pasadas")
    import sys; sys.exit(0 if pasados == total else 1)
```

### Estructura de `test_regression.py`

```bash
python test_regression.py --save    # congela baseline.json
python test_regression.py --check   # verifica contra baseline.json
```

Generar y verificar los 4 casos de la SPEC §9.3. Tolerancia: `1e-12`.

### Hito

```bash
python test_unit.py
# debe terminar con: 9/9 pruebas pasadas

python test_regression.py --save
python test_regression.py --check
# debe terminar sin errores
```

## Etapa 6 — `benchmark.py`

**Objetivo:** medir de forma reproducible la diferencia de velocidad.

### Puntos críticos

- Generar las señales **fuera** del bloque cronometrado.
- Estructura del bloque de medición:
  ```python
  tiempos = []
  for _ in range(REPETICIONES):
      t0 = time.perf_counter()
      convolve_direct(x, h)
      tiempos.append(time.perf_counter() - t0)
  t_promedio = sum(tiempos) / REPETICIONES
  ```
- El gate al inicio del script:
  ```python
  import subprocess, sys
  r = subprocess.run([sys.executable, "test_unit.py"], capture_output=True)
  if r.returncode != 0:
      print("ERROR: pruebas unitarias fallidas. Corregir antes de ejecutar el benchmark.")
      sys.exit(1)
  ```

### Hito

```bash
python benchmark.py
```

Produce tabla en consola y `resultados.json` con 8 entradas (N = 64 … 8192).
La columna `Error (máx)` debe ser siempre `< 1e-10`.

**Señal de alerta:** si `t_directa < t_fft` para N=8192, hay un error en la
implementación (probablemente se está llamando a una FFT optimizada por error).

## Etapa 7 — `plot_results.py`

**Objetivo:** convertir `resultados.json` en una figura que demuestre la teoría.

### Puntos críticos

- Para la gráfica log-log, añadir las curvas de referencia teóricas:
  ```python
  # ajustar c para que pasen cerca de los datos
  N_arr = np.array([d["N"] for d in datos])
  c1 = datos[-1]["t_directa"] / N_arr[-1]**2
  c2 = datos[-1]["t_fft"] / (N_arr[-1] * np.log2(N_arr[-1]))
  ax.plot(N_arr, c1 * N_arr**2,          '--', color='blue',   label='O(N²) ref.')
  ax.plot(N_arr, c2 * N_arr*np.log2(N_arr), '--', color='orange', label='O(N log N) ref.')
  ```
- Escala log-log: `ax.set_xscale('log', base=2)` y `ax.set_yscale('log')`.
- La gráfica 3 (error) en escala semilog-y es suficiente; si los errores son
  todos similares y pequeños, la curva será casi plana — eso es el resultado correcto.

### Hito

```bash
python plotBench.py
```

Genera `benchmark_conv1d.png`. Verificar visualmente:
1. Gráfica 1: la curva directa crece más rápido que la FFT para N grandes.
2. Gráfica 2: pendiente ≈ 2 para directa, pendiente ≈ 1 para FFT en log-log.
3. Gráfica 3: todos los errores por debajo de `1e-10`.

## Resumen de hitos

| Etapa | Archivo | Hito verificable |
|---|---|---|
| 1 | `signals.py` | `generate("delta", 8)` imprime `[1+0j, 0, …, 0]` |
| 2 | `conv_direct.py` | `conv(delta, h) == h` para h de ruido |
| 3 | `fft_manual.py` | Error de redondeo `ifft(fft(x))` < 1e-12 |
| 4 | `conv_fft.py` | Error entre métodos < 1e-10 para N=32 |
| 5 | `test_unit.py` + `test_regression.py` | `9/9 pruebas pasadas` + baseline guardado |
| 6 | `benchmark.py` | `resultados.json` con 8 entradas, errores < 1e-10 |
| 7 | `plot_results.py` | `benchmark_conv1d.png` con pendientes correctas |
