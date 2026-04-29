"""
conv_direct.py — Convolución lineal 1D mediante la definición directa.

    y[n] = sum_{k=0}^{Nx-1} x[k] * h[n-k],  n = 0, ..., Nx + Nh - 2

Implementación con bucles explícitos en Python. Sin llamadas a funciones
de convolución de NumPy o SciPy.
"""

import numpy as np

def convolve_direct(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """
    Convolución lineal completa de x y h.

    Parámetros
    x : np.ndarray (complex128)  — señal de entrada
    h : np.ndarray (complex128)  — kernel

    Retorna
    np.ndarray de tipo complex128 y longitud len(x) + len(h) - 1.
    """
    Nx = len(x)
    Nh = len(h)
    L  = Nx + Nh - 1
    y  = np.zeros(L, dtype=np.complex128)

    for n in range(L):
        for k in range(Nx):
            if 0 <= n - k < Nh:
                y[n] += x[k] * h[n - k]

    return y

# Verificación rápida (python conv_direct.py)
if __name__ == "__main__":
    from signals import generate

    print("=== Verificación de conv_direct.py ===\n")

    # Hito del plan: conv(x, delta) == x
    x = generate("noise", 8, seed=0)
    d = generate("delta", 8)
    y = convolve_direct(x, d)

    error_delta = np.max(np.abs(y[:8] - x))
    print(f"conv(noise, delta) — error vs. x original: {error_delta:.2e}")
    print(f"  {'PASS' if error_delta < 1e-10 else 'FAIL'}")

    # Caso U-D2: x=[1,2,3,...], h=[1,0,...]
    x2 = np.array([1, 2, 3, 0, 0, 0, 0, 0], dtype=np.complex128)
    h2 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    y2 = convolve_direct(x2, h2)
    esperado2 = np.array([1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    error2 = np.max(np.abs(y2 - esperado2))
    print(f"\nconv([1,2,3,0...], delta) — error: {error2:.2e}")
    print(f"  {'PASS' if error2 < 1e-10 else 'FAIL'}")

    # Caso U-D3: x=[1,2,3,...], h=[1,1,...]
    h3 = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    y3 = convolve_direct(x2, h3)
    esperado3 = np.array([1, 3, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    error3 = np.max(np.abs(y3 - esperado3))
    print(f"\nconv([1,2,3,0...], [1,1,0...]) — error: {error3:.2e}")
    print(f"  {'PASS' if error3 < 1e-10 else 'FAIL'}")

    print(f"\nLongitud del resultado: {len(y)} (esperado: {8 + 8 - 1})")
