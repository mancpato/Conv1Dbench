"""
plotBench.py — Visualización de resultados del benchmarking de convolución 1D.

Lee resultados.json y genera benchmark_conv1d.png con tres gráficas:
    1. Tiempo vs. N en escala lineal
    2. Tiempo vs. N en escala log-log con curvas de referencia teóricas
    3. Error numérico máximo vs. N

Uso:
    python plotBench.py
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Leer datos
with open("resultados.json") as f:
    contenido = json.load(f)

datos      = contenido["datos"]
N_arr      = np.array([d["N"]          for d in datos])
t_directa  = np.array([d["t_directa"] for d in datos])
t_fft      = np.array([d["t_fft"]     for d in datos])
errores    = np.array([d["error_max"] for d in datos])

# Figura
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Benchmarking de Convolución 1D — Directa vs. FFT", fontsize=13)

AZUL    = "#2176AE"
NARANJA = "#E07B39"
VERDE   = "#3A9E5F"
GRIS    = "#888888"

# Gráfica 1 — Tiempo en escala lineal
ax1 = axes[0]
ax1.plot(N_arr, t_directa, "o-", color=AZUL,    label="Directa O(N²)",   linewidth=2)
ax1.plot(N_arr, t_fft,     "s-", color=NARANJA,  label="FFT O(N log N)", linewidth=2)
ax1.set_xlabel("Tamaño de señal N")
ax1.set_ylabel("Tiempo promedio (s)")
ax1.set_title("Escala lineal")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xticks(N_arr)
ax1.set_xticklabels([str(n) for n in N_arr], rotation=45, ha="right")

# Gráfica 2 — Tiempo en escala log-log con referencias teóricas
ax2 = axes[1]
ax2.loglog(N_arr, t_directa, "o-", color=AZUL,   label="Directa O(N²)",  linewidth=2)
ax2.loglog(N_arr, t_fft,     "s-", color=NARANJA, label="FFT O(N log N)", linewidth=2)

# Curvas de referencia ajustadas al último punto de cada serie
c1 = t_directa[-1] / N_arr[-1]**2
c2 = t_fft[-1]     / (N_arr[-1] * np.log2(N_arr[-1]))
ax2.loglog(N_arr, c1 * N_arr**2,              "--", color=AZUL,   alpha=0.5, label="ref. N²")
ax2.loglog(N_arr, c2 * N_arr * np.log2(N_arr),"--", color=NARANJA,alpha=0.5, label="ref. N·log₂N")

ax2.set_xlabel("Tamaño de señal N")
ax2.set_ylabel("Tiempo promedio (s)")
ax2.set_title("Escala log-log")
ax2.legend(fontsize=8)
ax2.grid(True, which="both", alpha=0.3)
ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}"))

# Marcar punto de cruce aproximado
idx_cruce = np.argmin(np.abs(t_directa - t_fft))
ax2.axvline(N_arr[idx_cruce], color=GRIS, linestyle=":", linewidth=1.5)
ax2.text(N_arr[idx_cruce] * 1.05, ax2.get_ylim()[0] * 1.5,
         f"cruce ≈ N={N_arr[idx_cruce]}", fontsize=8, color=GRIS)

# Gráfica 3 — Error numérico
ax3 = axes[2]
ax3.semilogy(N_arr, errores, "D-", color=VERDE, linewidth=2, markersize=6)
ax3.axhline(1e-10, color=GRIS, linestyle="--", linewidth=1, label="tolerancia 1e-10")
ax3.set_xlabel("Tamaño de señal N")
ax3.set_ylabel("Error máximo absoluto")
ax3.set_title("Error numérico entre métodos")
ax3.legend()
ax3.grid(True, which="both", alpha=0.3)
ax3.set_xticks(N_arr)
ax3.set_xticklabels([str(n) for n in N_arr], rotation=45, ha="right")

# Guardar
plt.tight_layout()
plt.savefig("benchmark_conv1d.png", dpi=150, bbox_inches="tight")
print("Figura guardada en benchmark_conv1d.png")
plt.show()
