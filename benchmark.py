"""
benchmark.py — Experimento principal de benchmarking de convolución 1D.

Mide el tiempo promedio de convolución directa y via FFT para señales
de tamaño creciente. Guarda resultados en resultados.csv.

Uso:
    python benchmark.py
"""

import sys
import csv
import time
import subprocess
import numpy as np
import os
from signals import generate
from conv_direct import convolve_direct
from conv_fft import convolve_fft

TAMANIOS     = [2**k for k in range(6, 14)]   # 64, 128, ..., 8192
REPETICIONES = 5
SEED_BASE    = 42

# Gate: no correr si las pruebas unitarias fallan
def _verificar_tests():
    r = subprocess.run(
        ["python", "-X", "utf8", "test_unit.py"],
        capture_output=True,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    if r.returncode != 0:
        print("ERROR: pruebas unitarias fallidas. Corregir antes de ejecutar el benchmark.")
        print(r.stdout.decode("utf-8"))
        print(r.stderr.decode("utf-8"))
        sys.exit(1)

def _medir(fn, x, h):
    """Ejecuta fn(x, h) REPETICIONES veces y retorna el tiempo promedio."""
    tiempos = []
    for _ in range(REPETICIONES):
        t0 = time.perf_counter()
        fn(x, h)
        tiempos.append(time.perf_counter() - t0)
    return sum(tiempos) / REPETICIONES

if __name__ == "__main__":
    _verificar_tests()

    print("=== Benchmark de convolución 1D ===")
    print(f"Repeticiones por tamaño: {REPETICIONES}\n")
    print(f"{'N':>6}  {'Directa (s)':>13}  {'FFT (s)':>13}  {'Error (máx)':>13}")
    print(f"{'─'*6}  {'─'*13}  {'─'*13}  {'─'*13}")

    datos = []
    for N in TAMANIOS:
        x = generate("noise", N, seed=SEED_BASE)
        h = generate("noise", N, seed=SEED_BASE + 1)

        t_directa = _medir(convolve_direct, x, h)
        t_fft     = _medir(convolve_fft,    x, h)

        yd = convolve_direct(x, h)
        yf = convolve_fft(x, h)
        error = float(np.max(np.abs(yd - yf)))

        print(f"{N:>6}  {t_directa:>13.6f}  {t_fft:>13.6f}  {error:>13.2e}")
        datos.append((N, t_directa, t_fft, error))

    # Guardar resultados
    with open("resultados.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["# repeticiones", REPETICIONES, "seed_base", SEED_BASE])
        writer.writerow(["N", "t_directa_s", "t_fft_s", "error_max"])
        writer.writerows(datos)

    print(f"\nResultados guardados en resultados.csv")

    # Verificar que todos los errores están bajo la tolerancia
    errores_ok = all(d[3] < 1e-10 for d in datos)
    print(f"Todos los errores < 1e-10: {'SÍ' if errores_ok else 'NO — revisar implementación'}")
