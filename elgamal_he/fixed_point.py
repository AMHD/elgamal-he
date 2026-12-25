"""
Real values through fixed-point encoding.

The group only holds integers in [-max_message, max_message], so a real
value is scaled by 10**precision, rounded to the nearest integer, and that
integer is encrypted.  Adding or subtracting two values of the same
precision is exact integer arithmetic; the only approximation is the
rounding at encoding time.

Multiplying by a real scalar adds the scalar's precision to that of the
result (p1 and p2 decimal places give p1 + p2), and there is no homomorphic
division to reduce it again.  ``EncryptedFloat`` therefore carries its
precision: every operation returns a new value labelled with the right one,
decryption divides by the matching power of ten, and combining values of
different precision raises ``ScaleMismatchError``.

Precision and range share one budget: the encoded integer must fit in
[-max_message, max_message], so a higher precision leaves a smaller range of
representable values.  See ``max_representable_float``.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

from .exceptions import MessageOutOfRangeError, ScaleMismatchError

# Points are of the active backend's point type; this layer is curve-agnostic.
Point = Any
Ciphertext = Tuple[Point, Point]

DEFAULT_PRECISION = 6


class FixedPointEncoder:
    """Encodes/decodes floats as integers scaled by 10**precision."""

    def __init__(self, precision: int = DEFAULT_PRECISION):
        if isinstance(precision, bool) or not isinstance(precision, int):
            raise TypeError("precision must be an int (number of decimal places)")
        if precision < 0:
            raise ValueError("precision must be >= 0")
        self.precision = precision
        self.scale = 10 ** precision

    def encode(self, value: float) -> int:
        """Scale and round to the nearest integer (ties to even, as ``round``).

        The product ``value * 10**precision`` is formed in the type of
        ``value``, so a binary ``float`` goes through ordinary floating-point
        rounding before the integer rounding.  Pass a ``decimal.Decimal`` or
        ``fractions.Fraction`` when the decimal value must be encoded exactly.
        """
        try:
            return round(value * self.scale)
        except (ValueError, OverflowError):
            raise ValueError(
                f"Cannot fixed-point encode {value!r}: the value must be finite"
            ) from None

    def decode(self, encoded: int) -> float:
        return encoded / self.scale


class EncryptedFloat(NamedTuple):
    """A ciphertext together with the fixed-point precision it was encoded
    at (decimal places). ``value ~= decrypt(ciphertext) / 10**precision``.
    """
    ciphertext: Ciphertext
    precision: int


def max_representable_float(max_message: int, precision: int) -> float:
    """Largest magnitude float representable at a given precision without
    the encoded integer exceeding max_message."""
    return max_message / (10 ** precision)


def encrypt_float(he, public_key: Point, value: float,
                   precision: int = DEFAULT_PRECISION) -> EncryptedFloat:
    """Encrypt a float, fixed-point encoded to `precision` decimal places."""
    encoder = FixedPointEncoder(precision)
    encoded_int = encoder.encode(value)
    try:
        ciphertext = he.encrypt(public_key, encoded_int)
    except MessageOutOfRangeError:
        raise MessageOutOfRangeError(
            value, max_representable_float(he.max_message, precision)
        ) from None
    return EncryptedFloat(ciphertext, precision)


def decrypt_float(he, private_key: int, ef: EncryptedFloat) -> float:
    """Decrypt an EncryptedFloat back to a Python float."""
    encoder = FixedPointEncoder(ef.precision)
    encoded_int = he.decrypt(private_key, ef.ciphertext)
    return encoder.decode(encoded_int)


def _check_same_precision(ef1: EncryptedFloat, ef2: EncryptedFloat, op: str) -> None:
    if ef1.precision != ef2.precision:
        raise ScaleMismatchError(
            f"Cannot {op} EncryptedFloat values encoded at different "
            f"precisions ({ef1.precision} vs {ef2.precision} decimal "
            "places); re-encode one to match the other's precision first."
        )


def add_float(he, ef1: EncryptedFloat, ef2: EncryptedFloat) -> EncryptedFloat:
    """Enc(a) + Enc(b) -> Enc(a + b). Both operands must share a precision."""
    _check_same_precision(ef1, ef2, "add")
    return EncryptedFloat(he.add(ef1.ciphertext, ef2.ciphertext), ef1.precision)


def subtract_float(he, ef1: EncryptedFloat, ef2: EncryptedFloat) -> EncryptedFloat:
    """Enc(a) - Enc(b) -> Enc(a - b). Both operands must share a precision."""
    _check_same_precision(ef1, ef2, "subtract")
    return EncryptedFloat(he.subtract(ef1.ciphertext, ef2.ciphertext), ef1.precision)


def scalar_multiply_float(he, ef: EncryptedFloat, scalar,
                           precision: Optional[int] = None) -> EncryptedFloat:
    """k * Enc(a) -> Enc(k * a), for a known (unencrypted) scalar k.

    - Integer scalar: pass an int and omit `precision`. The result keeps
      ef's precision unchanged (multiplying by an integer doesn't add
      decimal places).
    - Float scalar: pass `precision` for how finely to encode the scalar
      itself. The result's precision becomes ef.precision + precision,
      since fixed-point multiplication adds decimal places together.
    """
    if precision is None:
        if not isinstance(scalar, int):
            raise TypeError(
                "scalar_multiply_float: pass `precision` when scalar is a "
                "float (it must be fixed-point encoded before multiplying); "
                "omit it only for an integer scalar."
            )
        return EncryptedFloat(he.scalar_multiply(ef.ciphertext, scalar), ef.precision)

    encoder = FixedPointEncoder(precision)
    scalar_int = encoder.encode(scalar)
    return EncryptedFloat(
        he.scalar_multiply(ef.ciphertext, scalar_int),
        ef.precision + precision,
    )


def add_constant_float(he, ef: EncryptedFloat, constant: float) -> EncryptedFloat:
    """Enc(a) + k -> Enc(a + k), for a known (unencrypted) float constant k,
    encoded at the same precision as ef (so the result's precision is
    unchanged).
    """
    encoder = FixedPointEncoder(ef.precision)
    constant_int = encoder.encode(constant)
    return EncryptedFloat(he.add_constant(ef.ciphertext, constant_int), ef.precision)


def re_randomize_float(he, public_key: Point, ef: EncryptedFloat) -> EncryptedFloat:
    """Re-randomize an EncryptedFloat's ciphertext (see ElGamalHE.re_randomize)."""
    return EncryptedFloat(he.re_randomize(public_key, ef.ciphertext), ef.precision)
