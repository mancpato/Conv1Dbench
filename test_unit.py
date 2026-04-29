"""
test_unit.py — Pruebas unitarias para el benchmarking de convolución 1D.

Casos cubiertos:
    U-F1..U-F4  mi_fft.py
    U-D1..U-D3  conv_direct.py
    U-C1..U-C2  conv_fft.py

Uso:
    python test_unit.py

Retorna código 0 si todos los tests pasan, 1 si alguno falla.
"""

import sys
import numpy as np
from signals import generate
from fft_manual import fft, ifft
from conv_direct import convolve_direct
from conv_fft import convolve_fft

TOL = 1e-10

# Runner
_resultados = []

def caso(nombre, condicion):
    estado = "PASS" if condicion else "FAIL"
    print(f"  [{estado}] {nombre}")
    _resultados.append(condicion)

# Tests mi_fft
def test_fft():
    print("--- fft_manual ---")

    # U-F1: FFT(delta) = [1, 1, ..., 1]
    X = fft(generate("delta", 8))
    caso("U-F1  FFT(delta) = vector de unos",
         np.max(np.abs(X - 1.0)) < TOL)

    # U-F2: FFT(constant) — bin 0 = N, resto ≈ 0
    C = fft(generate("constant", 8))
    caso("U-F2  FFT(constant): bin0=8, resto≈0",
         abs(C[0] - 8.0) < TOL and np.max(np.abs(C[1:])) < TOL)

    # U-F3: FFT(sine 1Hz, fs=8) — bin dominante = 1
    S = fft(generate("sine", 8, freq=1.0, fs=8.0))
    caso("U-F3  FFT(sine 1Hz fs=8): bin dominante = 1",
         np.argmax(np.abs(S)) == 1)

    # U-F4: prueba de redondeo ifft(fft(x)) ≈ x
    x = generate("noise", 64, seed=0)
    caso("U-F4  ifft(fft(noise64)) ≈ x",
         np.max(np.abs(ifft(fft(x)) - x)) < TOL)

# Tests conv_direct
def test_direct():
    print("--- conv_direct ---")

    # U-D1: conv(noise, delta) ≈ noise
    x = generate("noise", 8, seed=0)
    y = convolve_direct(x, generate("delta", 8))
    caso("U-D1  conv(noise, delta) ≈ noise",
         np.max(np.abs(y[:8] - x)) < TOL)

    # U-D2: conv([1,2,3,0...], [1,0...]) = [1,2,3,0...]
    x2 = np.array([1, 2, 3, 0, 0, 0, 0, 0], dtype=np.complex128)
    h2 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    esp2 = np.array([1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    caso("U-D2  conv([1,2,3,0...], delta) = [1,2,3,0...]",
         np.max(np.abs(convolve_direct(x2, h2) - esp2)) < TOL)

    # U-D3: conv([1,2,3,0...], [1,1,0...]) = [1,3,5,3,0...]
    h3 = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    esp3 = np.array([1, 3, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex128)
    caso("U-D3  conv([1,2,3,0...], [1,1,0...]) = [1,3,5,3,0...]",
         np.max(np.abs(convolve_direct(x2, h3) - esp3)) < TOL)

# Tests conv_fft
def test_fft_conv():
    print("--- conv_fft ---")

    # U-C1: conv_fft(noise, delta) ≈ noise
    x = generate("noise", 32, seed=1)
    y = convolve_fft(x, generate("delta", 32))
    caso("U-C1  conv_fft(noise, delta) ≈ noise",
         np.max(np.abs(y[:32] - x)) < TOL)

    # U-C2: conv_fft ≈ conv_direct
    x2 = generate("noise", 16, seed=2)
    h2 = generate("noise", 16, seed=3)
    caso("U-C2  conv_fft ≈ conv_direct (N=16)",
         np.max(np.abs(convolve_direct(x2, h2) - convolve_fft(x2, h2))) < TOL)

# Main
if __name__ == "__main__":
    print("=== Pruebas unitarias ===\n")
    test_fft()
    print()
    test_direct()
    print()
    test_fft_conv()

    total   = len(_resultados)
    pasados = sum(_resultados)
    print(f"\n{pasados}/{total} pruebas pasadas")
    sys.exit(0 if pasados == total else 1)
