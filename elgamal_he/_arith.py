"""Modular-arithmetic helpers, with optional ``gmpy2`` acceleration.

The library's own arithmetic (affine additions and the batched point
progressions behind the lookup table and the baby-step giant-step search)
reduces to multiplications and inversions modulo a 255- to 521-bit prime.
GMP is faster than CPython's integers for both, most of all for inversions,
so ``gmpy2`` is used when it can be imported and skipped when it cannot.
Results are identical either way, and no public function returns a
``gmpy2`` value.

``python-ecdsa``, which supplies the scalar multiplications, makes the same
choice at import time, so installing ``gmpy2`` accelerates both layers
(``pip install elgamal-he[fast]``).
"""

from __future__ import annotations

from typing import List, Sequence

try:  # pragma: no cover - exercised by the gmpy2 CI job
    from gmpy2 import invert as _gmpy2_invert
    from gmpy2 import mpz as _mpz

    HAVE_GMPY2 = True
except ImportError:  # pragma: no cover - exercised by the pure-Python CI job
    HAVE_GMPY2 = False


if HAVE_GMPY2:  # pragma: no cover

    def field(value):
        """Convert an integer to the fastest available integer type."""
        return _mpz(value)

    def modinv(value, modulus):
        """Return ``value**-1 mod modulus``; ZeroDivisionError if none exists."""
        return _gmpy2_invert(value, modulus)

else:  # pragma: no cover

    def field(value):
        """Convert an integer to the fastest available integer type."""
        return int(value)

    def modinv(value, modulus):
        """Return ``value**-1 mod modulus``; ZeroDivisionError if none exists."""
        try:
            return pow(value, -1, modulus)
        except ValueError as exc:  # "base is not invertible for the given modulus"
            raise ZeroDivisionError(str(exc)) from None


def batch_inverse(values: Sequence, modulus) -> List:
    """Invert every element of ``values`` modulo a prime with one inversion.

    Montgomery's simultaneous-inversion trick: three multiplications per
    element plus a single modular inversion for the whole batch.  Raises
    ``ZeroDivisionError`` if any element is zero modulo ``modulus``; callers
    use that as the signal to fall back to one-at-a-time arithmetic, which
    knows how to handle the exceptional cases of the addition law.
    """
    count = len(values)
    if count == 0:
        return []
    prefix = [None] * count
    acc = 1
    for i in range(count):
        prefix[i] = acc
        acc = acc * values[i] % modulus
    if acc == 0:
        raise ZeroDivisionError("batch contains an element that is zero mod p")
    inv = modinv(acc, modulus)
    out = [None] * count
    for i in range(count - 1, -1, -1):
        out[i] = prefix[i] * inv % modulus
        inv = inv * values[i] % modulus
    return out
