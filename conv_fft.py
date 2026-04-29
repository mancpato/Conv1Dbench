"""
conv_fft.py — Convolución lineal 1D mediante el Teorema de la Convolución.

    y = ifft(fft(x_p) * fft(h_p))[:L]

donde x_p y h_p son x y h con zero-padding hasta la siguiente potencia de 2
mayor o igual a L = len(x) + len(h) - 1.
"""

import numpy as np
from fft_manual import fft, ifft

def convolve_fft(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """
    Convolución lineal de x y h usando FFT manual.

    Parámetros
    x : np.ndarray (complex128) — señal de entrada
    h : np.ndarray (complex128) — kernel

    Retorna
    np.ndarray complex128 de longitud len(x) + len(h) - 1.
    """
    x = np.asarray(x, dtype=np.complex128)
    h = np.asarray(h, dtype=np.complex128)

    L = len(x) + len(h) - 1    # longitud de la convolución lineal

    # siguiente potencia de 2 >= L
    M = 1
    while M < L:
        M <<= 1

    # zero-padding
    x_p = np.zeros(M, dtype=np.complex128)
    h_p = np.zeros(M, dtype=np.complex128)
    x_p[:len(x)] = x
    h_p[:len(h)] = h

    # Teorema de la convolución
    Y = fft(x_p) * fft(h_p)    # producto punto a punto (NumPy, permitido)
    y = ifft(Y)

    return y[:L]                # truncar: los elementos y[L:] son artefactos


# Verificación rápida (python conv_fft.py)
if __name__ == "__main__":
    from signals import generate
    from conv_direct import convolve_direct

    print("=== Verificación de conv_fft.py ===\n")

    # U-C1: conv_fft(x, delta) ≈ x
    x = generate("noise", 32, seed=1)
    d = generate("delta", 32)
    y = convolve_fft(x, d)
    error_c1 = np.max(np.abs(y[:32] - x))
    print(f"U-C1  conv_fft(noise, delta) ≈ noise — error: {error_c1:.2e}")
    print(f"      {'PASS' if error_c1 < 1e-10 else 'FAIL'}")

    # U-C2: conv_fft ≈ conv_direct
    x2 = generate("noise", 16, seed=2)
    h2 = generate("noise", 16, seed=3)
    yd = convolve_direct(x2, h2)
    yf = convolve_fft(x2, h2)
    error_c2 = np.max(np.abs(yd - yf))
    print(f"\nU-C2  conv_fft ≈ conv_direct (N=16) — error: {error_c2:.2e}")
    print(f"      {'PASS' if error_c2 < 1e-10 else 'FAIL'}")

    # Verificación de longitud
    L_esperado = 16 + 16 - 1
    print(f"\nLongitud del resultado: {len(yf)} (esperado: {L_esperado})")
    print(f"      {'PASS' if len(yf) == L_esperado else 'FAIL'}")
