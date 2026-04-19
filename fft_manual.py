"""
fft_manual.py — FFT e IFFT manuales (Cooley-Tukey radix-2 recursivo).

Funciones públicas:
    fft(x)   — Transformada Discreta de Fourier
    ifft(X)  — Transformada Inversa

Restricción: la longitud de la señal debe ser potencia de 2.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Validación interna
# ---------------------------------------------------------------------------

def _es_potencia_de_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# Transformadas
# ---------------------------------------------------------------------------

def fft(x: np.ndarray) -> np.ndarray:
    """
    FFT recursiva de Cooley-Tukey (decimación en tiempo, radix-2).

    Parámetros
    ----------
    x : np.ndarray — señal de entrada, longitud potencia de 2.

    Retorna
    -------
    np.ndarray complex128 — espectro de longitud len(x).
    """
    x = np.asarray(x, dtype=np.complex128)
    N = len(x)

    if not _es_potencia_de_2(N):
        raise ValueError(f"N debe ser potencia de 2, se recibió N={N}")

    # Caso base
    if N == 1:
        return x.copy()

    # Dividir en mitades par e impar
    par   = fft(x[0::2])
    impar = fft(x[1::2])

    # Factores de giro: W_k = exp(-2πj·k/N), k = 0..N/2-1
    k = np.arange(N // 2)
    W = np.exp(-2j * np.pi * k / N)

    return np.concatenate([par + W * impar,
                           par - W * impar])


def ifft(X: np.ndarray) -> np.ndarray:
    """
    IFFT mediante la propiedad de conjugación:
        ifft(X) = conj(fft(conj(X))) / N

    Reutiliza fft() sin duplicar lógica.

    Parámetros
    ----------
    X : np.ndarray — espectro, longitud potencia de 2.

    Retorna
    -------
    np.ndarray complex128 — señal reconstruida de longitud len(X).
    """
    X = np.asarray(X, dtype=np.complex128)
    N = len(X)
    return np.conj(fft(np.conj(X))) / N


# ---------------------------------------------------------------------------
# Verificación rápida (python fft_manual.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from signals import generate

    print("=== Verificación de fft_manual.py ===\n")

    # U-F1: FFT(delta) = [1, 1, ..., 1]
    d = generate("delta", 8)
    D = fft(d)
    error_f1 = np.max(np.abs(D - 1.0))
    print(f"U-F1  FFT(delta) = vector de unos — error: {error_f1:.2e}")
    print(f"      {'PASS' if error_f1 < 1e-10 else 'FAIL'}")

    # U-F2: FFT(constante) — solo bin 0 distinto de cero
    c = generate("constant", 8)
    C = fft(c)
    error_f2_dc   = abs(C[0] - 8.0)          # bin DC debe ser N=8
    error_f2_rest = np.max(np.abs(C[1:]))     # resto debe ser ~0
    print(f"\nU-F2  FFT(constant): bin0={C[0].real:.1f} (esperado 8), resto<1e-10")
    print(f"      {'PASS' if error_f2_dc < 1e-10 and error_f2_rest < 1e-10 else 'FAIL'}")

    # U-F3: FFT(sine freq=1, fs=8) — bin 1 es el dominante
    s = generate("sine", 8, freq=1.0, fs=8.0)
    S = fft(s)
    bin_dominante = np.argmax(np.abs(S))
    print(f"\nU-F3  FFT(sine 1Hz, fs=8): bin dominante={bin_dominante} (esperado 1)")
    print(f"      {'PASS' if bin_dominante == 1 else 'FAIL'}")

    # U-F4: prueba de redondeo ifft(fft(x)) ≈ x
    x = generate("noise", 64, seed=0)
    error_f4 = np.max(np.abs(ifft(fft(x)) - x))
    print(f"\nU-F4  ifft(fft(noise64)) ≈ x — error: {error_f4:.2e}")
    print(f"      {'PASS' if error_f4 < 1e-10 else 'FAIL'}")

