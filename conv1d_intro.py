"""
conv1d_intro.py — Benchmarking de convolución 1D (versión introductoria)

Compara experimentalmente:
    - Convolución directa  O(NxN)  con bucles Python
    - Convolución vía FFT  O(N log N)  con numpy.fft
"""

import time
import numpy as np
import matplotlib.pyplot as plt

# Algoritmos
def conv_directa(x, h):
    Nx, Nh = len(x), len(h)
    L = Nx + Nh - 1
    y = np.zeros(L)
    for n in range(L):
        for k in range(Nx):
            if 0 <= n - k < Nh:
                y[n] += x[k] * h[n - k]
    return y

def conv_fft(x, h):
    L = len(x) + len(h) - 1          # longitud de la convolución lineal
    X = np.fft.fft(x, n=L)           # zero-padding incluido en el parámetro n
    H = np.fft.fft(h, n=L)
    return np.fft.ifft(X * H).real

# Validación rápida antes de medir
def validar():
    x = np.random.default_rng(0).uniform(-1, 1, 32)
    h = np.random.default_rng(1).uniform(-1, 1, 32)
    error = np.max(np.abs(conv_directa(x, h) - conv_fft(x, h)))
    print(f"Validación: error entre métodos = {error:.2e}")
    if error > 1e-10:
        raise RuntimeError("Los métodos no coinciden — revisar implementación.")
    print("OK — ambos métodos producen el mismo resultado.\n")

# Inicia benchmark
TAM     = [2**k for k in range(4, 13)]   # 16, 32, ..., 2048
REPETICIONES = 3

def medir(fn, x, h):
    tiempos = []
    for _ in range(REPETICIONES):
        t0 = time.perf_counter()
        fn(x, h)
        tiempos.append(time.perf_counter() - t0)
    return sum(tiempos) / REPETICIONES

rng = np.random.default_rng(42)
t_directa, t_fft = [], []

print(f"{'N':>6}  {'Directa (s)':>12}  {'FFT (s)':>12}")
print(f"{'─'*6}  {'─'*12}  {'─'*12}")

for N in TAM:
    x = rng.uniform(-1, 1, N)
    h = rng.uniform(-1, 1, N)
    td = medir(conv_directa, x, h)
    tf = medir(conv_fft,     x, h)
    t_directa.append(td)
    t_fft.append(tf)
    print(f"{N:>6}  {td:>12.6f}  {tf:>12.6f}")

# Gráfica log-log
N_arr = np.array(TAM)
fig, ax = plt.subplots(figsize=(8, 5))

ax.loglog(N_arr, t_directa, "o-", color="#2176AE", linewidth=2, label="Directa  O(N²)")
ax.loglog(N_arr, t_fft,     "s-", color="#E07B39", linewidth=2, label="FFT  O(N log N)")

ax.set_xlabel("Tamaño de señal N")
ax.set_ylabel("Tiempo promedio (s)")
ax.set_title("Convolución 1D — Directa vs. FFT")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("conv1d_intro.png", dpi=150)
print("\nGráfica guardada en conv1d_intro.png")
plt.show()

# Punto de cruce
validar()
for i in range(1, len(TAM)):
    if t_fft[i] < t_directa[i]:
        print(f"La FFT supera a la directa a partir de N = {TAM[i]}")
        break
