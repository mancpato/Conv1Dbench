"""
test_regression.py — Pruebas de regresión para el benchmarking de convolución 1D.

Guarda o verifica resultados numéricos contra un baseline fijo (baseline.json).

Uso:
    python test_regression.py --save    # genera baseline.json
    python test_regression.py --check   # verifica contra baseline.json

Retorna código 0 si todo pasa, 1 si algo falla.
"""

import sys
import json
import numpy as np
from conv_direct import convolve_direct
from conv_fft import convolve_fft
from signals import generate

TOL = 1e-12
BASELINE = "baseline.json"

# Casos fijos: (método, N, seed_x, seed_h)
CASOS = [
    ("direct", 64,  10, 20),
    ("direct", 256, 10, 20),
    ("fft",    64,  10, 20),
    ("fft",    256, 10, 20),
]

# Cálculo de resultados
def _calcular(metodo, N, seed_x, seed_h):
    x = generate("noise", N, seed=seed_x)
    h = generate("noise", N, seed=seed_h)
    y = convolve_direct(x, h) if metodo == "direct" else convolve_fft(x, h)
    return {
        "primeros_8_real": y[:8].real.tolist(),
        "primeros_8_imag": y[:8].imag.tolist(),
        "norma_l2":        float(np.linalg.norm(y)),
    }

# Modos --save y --check
def guardar():
    datos = {}
    for metodo, N, sx, sh in CASOS:
        clave = f"{metodo}_N{N}_sx{sx}_sh{sh}"
        datos[clave] = _calcular(metodo, N, sx, sh)
        print(f"  guardado: {clave}")
    with open(BASELINE, "w") as f:
        json.dump(datos, f, indent=2)
    print(f"\nBaseline guardado en {BASELINE}")


def verificar():
    try:
        with open(BASELINE) as f:
            baseline = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: {BASELINE} no existe. Ejecutar primero con --save.")
        sys.exit(1)

    fallos = 0
    for metodo, N, sx, sh in CASOS:
        clave = f"{metodo}_N{N}_sx{sx}_sh{sh}"
        actual = _calcular(metodo, N, sx, sh)
        ref    = baseline[clave]

        err_real = max(abs(a - b) for a, b in zip(actual["primeros_8_real"], ref["primeros_8_real"]))
        err_imag = max(abs(a - b) for a, b in zip(actual["primeros_8_imag"], ref["primeros_8_imag"]))
        err_norm = abs(actual["norma_l2"] - ref["norma_l2"])
        ok = err_real < TOL and err_imag < TOL and err_norm < TOL

        estado = "PASS" if ok else "FAIL"
        print(f"  [{estado}] {clave}  (err_real={err_real:.1e}, err_norm={err_norm:.1e})")
        if not ok:
            fallos += 1

    total = len(CASOS)
    print(f"\n{total - fallos}/{total} casos de regresión pasados")
    sys.exit(0 if fallos == 0 else 1)

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("--save", "--check"):
        print("Uso: python test_regression.py --save | --check")
        sys.exit(1)

    print("=== Pruebas de regresión ===\n")
    if sys.argv[1] == "--save":
        guardar()
    else:
        verificar()
