"""Short-Weierstrass backend.

Curve parameters and the public point types come from ``tinyec``: a point is
a ``tinyec.ec.Point`` (or its ``Inf`` object for the identity) with integer
``x``/``y`` attributes, so application code can use ``he.curve`` and point
coordinates directly.

The arithmetic does not.  ``tinyec`` adds points in affine coordinates with a
recursive pure-Python extended Euclid for every inversion, which makes a
single P-256 scalar multiplication cost tens of milliseconds on a small ARM
board.  This backend therefore

* delegates scalar multiplication to ``python-ecdsa``'s Jacobian-coordinate
  ``PointJacobi`` (with its precomputed table for the base point),
* adds two points with one affine addition whose inversion is ``pow(x, -1, p)``
  or ``gmpy2.invert``, and
* evaluates runs of equally spaced points -- the workload of table
  construction and of baby-step giant-step -- in blocks that share a single
  inversion (:class:`_WeierstrassStepper`).

The group, the encodings and every result are those of ``tinyec``'s own
operators; the test suite checks the two against each other.

None of it is constant-time.  See the security notes in the README.
"""

from __future__ import annotations

from typing import Any, Hashable, List, Tuple

from ecdsa import ellipticcurve as _ec
from tinyec import registry
from tinyec.ec import Inf, Point

from .._arith import batch_inverse, field, modinv
from ..exceptions import (
    PointValidationError,
    SerializationError,
    UnsupportedCurveError,
)
from .base import GroupBackend, Stepper

#: Curves given first-class metadata.  Any other name accepted by tinyec's
#: registry also works and is reported under its registry name.
KNOWN_CURVES = {
    "secp256r1": ("NIST P-256", 128),
    "secp384r1": ("NIST P-384", 192),
    "secp521r1": ("NIST P-521", 256),
}


class _AffinePoint(Point):
    """A ``tinyec`` point built from coordinates already known to be valid.

    ``tinyec.ec.Point.__init__`` re-evaluates the curve equation for every
    point it constructs.  That is the right default for coordinates of
    unknown origin and pure overhead for the output of a group operation, so
    internal results skip it.  Anything decoded from bytes is still checked
    explicitly in :meth:`WeierstrassBackend.decode_point`.
    """

    def __init__(self, curve, x, y):  # pylint: disable=super-init-not-called
        self.curve = curve
        self.x = x
        self.y = y
        self.p = curve.field.p
        self.on_curve = True


def _tonelli_shanks_sqrt(n: int, p: int) -> int:
    """Modular square root of n mod prime p (any prime, not just p % 4 == 3)."""
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        raise SerializationError("No square root exists for this point's x-coordinate")
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)

    # General Tonelli-Shanks
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, t2i = 0, t
        while t2i != 1:
            t2i = (t2i * t2i) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r


class _WeierstrassStepper(Stepper):
    """Batched ``center + j * step`` in affine coordinates.

    For a fixed centre ``C`` and precomputed ``S_j = j * step``, the chord
    slopes of ``C + S_j`` and ``C - S_j`` have the same denominator
    ``x(S_j) - x(C)``.  Inverting all ``block`` denominators together
    (Montgomery's trick) yields ``2 * block`` sums for one field inversion.

    The chord formula has no meaning when a denominator vanishes, i.e. when
    ``C`` is the identity or equals some ``+-S_j``.  Those inputs are
    legitimate -- a giant-step search runs into the identity whenever the
    plaintext is an exact multiple of the stride -- so they are detected and
    handed to the generic one-at-a-time path, which handles doubling and the
    identity properly.
    """

    def __init__(self, backend: "WeierstrassBackend", step: Any, block: int):
        super().__init__(backend, step, block)
        if any(point.x is None for point in self.offsets):
            # Only possible for a step of tiny order, which no curve
            # reachable here has; keep the generic path rather than assume.
            self._batched = False
            return
        self._batched = True
        self._prime = field(backend.field_prime)
        self._ox = [field(point.x) for point in self.offsets]
        self._oy = [field(point.y) for point in self.offsets]

    def _inverses(self, center: Any):
        """Return ``(xc, yc, inverses)`` or ``None`` if the batch is exceptional."""
        if not self._batched or center.x is None:
            return None
        xc = field(center.x)
        try:
            inverses = batch_inverse([xj - xc for xj in self._ox], self._prime)
        except ZeroDivisionError:
            return None
        return xc, field(center.y), inverses

    def sym_keys(self, center: Any) -> List[Any]:
        prepared = self._inverses(center)
        if prepared is None:
            return super().sym_keys(center)
        xc, yc, inverses = prepared
        prime, ox, oy, block = self._prime, self._ox, self._oy, self.block
        out: List[Any] = [None] * (2 * block + 1)
        out[block] = int(xc)
        for j in range(block):
            xj, yj, inv = ox[j], oy[j], inverses[j]
            total = xc + xj
            slope = (yj - yc) * inv % prime          # C + S_j
            out[block + 1 + j] = int((slope * slope - total) % prime)
            slope = (yj + yc) * inv % prime          # C - S_j (slope up to sign)
            out[block - 1 - j] = int((slope * slope - total) % prime)
        return out

    def sym_coords(self, center: Any) -> List[Tuple[Any, int]]:
        prepared = self._inverses(center)
        if prepared is None:
            return super().sym_coords(center)
        xc, yc, inverses = prepared
        prime, ox, oy, block = self._prime, self._ox, self._oy, self.block
        out: List[Any] = [None] * (2 * block + 1)
        out[block] = (int(xc), int(yc))
        for j in range(block):
            xj, yj, inv = ox[j], oy[j], inverses[j]
            total = xc + xj
            slope = (yj - yc) * inv % prime          # C + S_j
            x3 = (slope * slope - total) % prime
            out[block + 1 + j] = (int(x3), int((slope * (xc - x3) - yc) % prime))
            slope = (yj + yc) * inv % prime          # C - S_j: true slope is -slope
            x3 = (slope * slope - total) % prime
            out[block - 1 - j] = (int(x3), int((slope * (x3 - xc) - yc) % prime))
        return out


class WeierstrassBackend(GroupBackend):
    """Prime-order group of a short-Weierstrass curve."""

    family = "weierstrass"
    backend = "tinyec"
    #: Where the group arithmetic actually runs.
    arithmetic = "python-ecdsa (Jacobian) + batched affine"
    point_encoding = "sec1-compressed"
    cache_encoding = "sym-coordinate-fingerprint"

    def __init__(self, curve_name: str):
        try:
            self.curve = registry.get_curve(curve_name)
        except Exception as exc:  # tinyec raises different errors by version
            raise UnsupportedCurveError(f"Unknown curve {curve_name!r}") from exc
        self.name = curve_name
        display, strength = KNOWN_CURVES.get(curve_name, (curve_name, None))
        self.display_name = display
        self.security_strength_bits = strength
        self._identity = Inf(self.curve)

        sub = self.curve.field
        self._p = int(sub.p)
        self._n = int(sub.n)
        self._a = int(self.curve.a) % self._p
        self._b = int(self.curve.b) % self._p
        # The same curve, described to python-ecdsa.  Passing the order lets
        # it reduce scalars, and ``generator=True`` turns on its fixed-base
        # table, which is built lazily on the first multiplication.
        self._fp_curve = _ec.CurveFp(self._p, self._a, self._b, int(sub.h))
        self._jacobi_generator = _ec.PointJacobi(
            self._fp_curve, int(sub.g[0]), int(sub.g[1]), 1, self._n, generator=True
        )

    # -- parameters ----------------------------------------------------- #

    @property
    def order(self) -> int:
        return self._n

    @property
    def cofactor(self) -> int:
        return self.curve.field.h

    @property
    def field_prime(self) -> int:
        return self._p

    @property
    def generator(self) -> Point:
        return self.curve.g

    @property
    def identity(self) -> Inf:
        return self._identity

    # -- arithmetic ----------------------------------------------------- #

    def _require_this_curve(self, p: Any) -> None:
        """Raise ``PointValidationError`` for a point of another curve."""
        curve = getattr(p, "curve", None)
        if curve is not self.curve and curve != self.curve:
            raise PointValidationError(f"Point does not belong to curve {self.name}")

    def add(self, p: Any, q: Any) -> Any:
        self._require_this_curve(p)
        self._require_this_curve(q)
        x1 = p.x
        if x1 is None:
            return q
        x2 = q.x
        if x2 is None:
            return p
        prime = self._p
        y1, y2 = p.y, q.y
        if x1 == x2:
            if (y1 + y2) % prime == 0:
                return self._identity
            slope = (3 * x1 * x1 + self._a) * modinv(2 * y1, prime) % prime
        else:
            slope = (y2 - y1) * modinv(x2 - x1, prime) % prime
        x3 = (slope * slope - x1 - x2) % prime
        y3 = (slope * (x1 - x3) - y1) % prime
        return _AffinePoint(self.curve, int(x3), int(y3))

    def neg(self, p: Any) -> Any:
        """Return -point, i.e. (x, -y mod p). The point at infinity negates to itself."""
        self._require_this_curve(p)
        if p.x is None:
            return p
        return _AffinePoint(self.curve, p.x, (-p.y) % self._p)

    def _from_jacobi(self, result: Any) -> Any:
        if result is _ec.INFINITY or result == _ec.INFINITY:
            return self._identity
        result = result.scale()
        return _AffinePoint(self.curve, int(result.x()), int(result.y()))

    def scalar_mul(self, k: int, p: Any) -> Any:
        self._require_this_curve(p)
        # Every non-identity point here has prime order n (cofactor 1), so
        # the scalar can be reduced; that also folds in negative scalars.
        k %= self._n
        if k == 0 or p.x is None:
            return self._identity
        if k == 1:
            return p
        jacobi = _ec.PointJacobi(self._fp_curve, p.x, p.y, 1, self._n)
        return self._from_jacobi(jacobi * k)

    def base_mul(self, k: int) -> Any:
        k %= self._n
        if k == 0:
            return self._identity
        if k == 1:
            return self.curve.g
        return self._from_jacobi(self._jacobi_generator * k)

    def is_identity(self, p: Any) -> bool:
        return p.x is None

    def sym_coords(self, p: Any) -> Tuple[Any, int]:
        x = p.x
        if x is None:
            return None, 0
        return x, p.y

    def stepper(self, step: Any, block: int) -> Stepper:
        return _WeierstrassStepper(self, step, block)

    # -- encoding / validation ------------------------------------------ #

    def _byte_len(self) -> int:
        return (self._p.bit_length() + 7) // 8

    def point_key(self, p: Any) -> Hashable:
        return (p.x, p.y)

    def encode_point(self, p: Any, compressed: bool = True) -> bytes:
        """SEC1 encoding. The point at infinity encodes as the single byte 0x00."""
        if p.x is None:
            return b"\x00"
        n = self._byte_len()
        x_bytes = int(p.x).to_bytes(n, "big")
        if not compressed:
            return b"\x04" + x_bytes + int(p.y).to_bytes(n, "big")
        prefix = b"\x02" if p.y % 2 == 0 else b"\x03"
        return prefix + x_bytes

    def decode_point(self, data: bytes, validate_subgroup: bool = True) -> Any:
        """Decode SEC1 bytes, rejecting anything that is not a group element."""
        data = bytes(data)
        if data == b"\x00":
            return self._identity
        if not data:
            raise SerializationError("Empty point encoding")
        n = self._byte_len()
        p = self._p
        tag = data[0]
        if tag == 0x04:
            if len(data) != 1 + 2 * n:
                raise SerializationError("Invalid uncompressed point length")
            x = int.from_bytes(data[1:1 + n], "big")
            y = int.from_bytes(data[1 + n:], "big")
        elif tag in (0x02, 0x03):
            if len(data) != 1 + n:
                raise SerializationError("Invalid compressed point length")
            x = int.from_bytes(data[1:], "big")
            if x >= p:
                raise SerializationError("Non-canonical point encoding: x >= p")
            rhs = (x ** 3 + self._a * x + self._b) % p
            y = _tonelli_shanks_sqrt(rhs, p)
            if (y % 2 == 0) != (tag == 0x02):
                y = p - y
        else:
            raise SerializationError(f"Unrecognized point encoding tag: {tag:#x}")

        if x >= p or y >= p:
            raise SerializationError("Non-canonical point encoding: coordinate >= p")
        if not self.curve.on_curve(x, y):
            raise PointValidationError(
                f"Decoded point is not on curve {self.name}"
            )
        # Every curve reachable through this backend has cofactor 1, so an
        # on-curve point is automatically in the prime-order subgroup and
        # ``validate_subgroup`` costs nothing to honour either way.
        return _AffinePoint(self.curve, x, y)

    def validate_point(self, p: Any, allow_identity: bool = True) -> None:
        self._require_this_curve(p)
        if self.is_identity(p):
            if not allow_identity:
                raise PointValidationError("Identity is not an acceptable point here")
            return
        if not (0 <= p.x < self._p and 0 <= p.y < self._p):
            raise PointValidationError("Point coordinate outside the base field")
        if not self.curve.on_curve(p.x, p.y):
            raise PointValidationError(f"Point is not on curve {self.name}")
        # All curves reachable through this backend have cofactor 1, so every
        # curve point already lies in the prime-order subgroup.  Verify the
        # cofactor rather than assuming it, and fall back to an explicit
        # n*P == O check if a cofactor > 1 curve is ever added here.
        if self.cofactor != 1:  # pragma: no cover - no such curve in tinyec's registry
            jacobi = _ec.PointJacobi(self._fp_curve, p.x, p.y, 1)
            if not (jacobi * self._n == _ec.INFINITY):
                raise PointValidationError(
                    "Point is not in the prime-order subgroup"
                )

    def describe(self) -> dict:
        info = super().describe()
        info["security_strength_bits"] = self.security_strength_bits
        return info
