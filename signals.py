"""
signals.py — Generador de señales de prueba para
                el benchmarking de convolución 1D.

Única función pública:
        generate(kind, N, **kwargs) -> np.ndarray (complex128)

Tipos disponibles:
    "noise"    — Ruido blanco uniforme en [-1, 1]. Parámetro: seed (int, opcional)
    "sine"     — Sinusoide pura.                   Parámetros: freq (Hz), fs (Hz)
    "delta"    — Impulso unitario en n=0.
    "constant" — Señal constante igual a 1.0.
    "gaussian" — Gaussiana centrada en N//2.        Parámetro: sigma (float)
"""
import numpy as np

# Validación interna
def _es_potencia_de_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0

# Generadores individuales (privados)
def _noise(N: int, seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, N)

def _sine(N: int, freq: float, fs: float) -> np.ndarray:
    t = np.arange(N) / fs
    return np.sin(2 * np.pi * freq * t)

def _delta(N: int) -> np.ndarray:
    x = np.zeros(N)
    x[0] = 1.0
    return x

def _constant(N: int) -> np.ndarray:
    return np.ones(N)

def _gaussian(N: int, sigma: float) -> np.ndarray:
    centro = N // 2
    n = np.arange(N)
    return np.exp(-0.5 * ((n - centro) / sigma) ** 2)

# Función pública
_TIPOS = ("noise", "sine", "delta", "constant", "gaussian")

def generate(kind: str, N: int, **kwargs) -> np.ndarray:
    """
    Genera una señal de prueba de longitud N.

    Parámetros
    kind : str
        Tipo de señal. Uno de: "noise", "sine", "delta", "constant", "gaussian".
    N : int
        Longitud de la señal. Debe ser potencia de 2.
    **kwargs
        Parámetros adicionales según el tipo (ver módulo docstring).

    Retorna
    np.ndarray de tipo complex128 y longitud N.

    Excepciones
    ValueError  — Si N no es potencia de 2 o si kind no es reconocido.
    TypeError   — Si falta un parámetro requerido por el tipo de señal.
    """
    if not _es_potencia_de_2(N):
        raise ValueError(f"N debe ser potencia de 2, se recibió N={N}")

    if kind not in _TIPOS:
        raise ValueError(f"Tipo desconocido: '{kind}'. Opciones: {_TIPOS}")

    if kind == "noise":
        x = _noise(N, seed=kwargs.get("seed", None))

    elif kind == "sine":
        if "freq" not in kwargs or "fs" not in kwargs:
            raise TypeError("'sine' requiere parámetros: freq (Hz) y fs (Hz)")
        x = _sine(N, freq=kwargs["freq"], fs=kwargs["fs"])

    elif kind == "delta":
        x = _delta(N)

    elif kind == "constant":
        x = _constant(N)

    elif kind == "gaussian":
        if "sigma" not in kwargs:
            raise TypeError("'gaussian' requiere parámetro: sigma (float)")
        x = _gaussian(N, sigma=kwargs["sigma"])

    return x.astype(np.complex128)

# Verificación rápida (ejecutar directamente: python signals.py)
if __name__ == "__main__":
    print("=== Verificación de signals.py ===\n")

    d = generate("delta", 8)
    print(f"delta N=8:    {d}")

    c = generate("constant", 8)
    print(f"constant N=8: {c}")

    n = generate("noise", 16, seed=42)
    print(f"noise N=16:   dtype={n.dtype}, shape={n.shape}, min={n.real.min():.4f}, max={n.real.max():.4f}")

    s = generate("sine", 16, freq=1.0, fs=16.0)
    print(f"sine N=16:    primeros 4 valores = {s[:4]}")

    g = generate("gaussian", 16, sigma=2.0)
    print(f"gaussian N=16: pico en n={g.real.argmax()}, valor={g.real.max():.6f}")

    print("\n--- Prueba de error esperado ---")
    try:
        generate("noise", 10)
    except ValueError as e:
        print(f"ValueError (correcto): {e}")

    try:
        generate("sine", 8, freq=1.0)   # falta fs
    except TypeError as e:
        print(f"TypeError (correcto):  {e}")
