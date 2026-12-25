"""Alternative constructions the benchmark compares design choices against.

Nothing in this module is used by the library.  Each piece isolates one
decision so that ``bench.py`` can measure what it is worth:

* :class:`TinyecOperators` and :class:`EcdsaEdwardsOperators` call the point
  operators of ``tinyec`` and ``python-ecdsa`` directly, one operation at a
  time.  ``bench.py primitives`` times them next to the library's arithmetic.
* :class:`PointDictTable` and :class:`KeyDictTable` are lookup tables held in
  Python dictionaries.  They are filled through the library's own batched
  arithmetic, so ``bench.py tables`` compares table *representations* (a
  dictionary of points, a dictionary keyed by the negation-invariant
  coordinate, and the library's packed fingerprint array) and nothing else.
"""

from __future__ import annotations

from typing import Any, Dict

from ecdsa import curves as _ecdsa_curves
from ecdsa import ellipticcurve as _ec
from tinyec import registry
from tinyec.ec import Inf, Point

EDWARDS = ("Ed25519", "Ed448")


class TinyecOperators:
    """tinyec's ``+`` and ``*``, with the one guard they need (``Inf + Inf`` raises)."""

    def __init__(self, name: str):
        self.curve = registry.get_curve(name)
        self.order = self.curve.field.n
        self.generator = self.curve.g
        self.identity = Inf(self.curve)
        self._p = self.curve.field.p

    def add(self, p, q):
        if p.x is None:
            return q
        if q.x is None:
            return p
        return p + q

    def neg(self, p):
        if p.x is None:
            return p
        return Point(self.curve, p.x, (-p.y) % self._p)

    def mul(self, k: int, p):
        if k == 0 or p.x is None:
            return self.identity
        if k < 0:
            return self.neg((-k) * p)
        return k * p

    def key(self, p):
        return (p.x, p.y)


class EcdsaEdwardsOperators:
    """python-ecdsa Edwards points, one operation and one normalization at a time."""

    def __init__(self, name: str):
        curve = getattr(_ecdsa_curves, name)
        self.curve = curve.curve
        self.generator = curve.generator
        self.order = int(self.generator.order())
        self._p = int(self.curve.p())
        self.identity = _ec.PointEdwards(self.curve, 0, 1, 1, 0, self.order)

    def _norm(self, p):
        if p is _ec.INFINITY or not isinstance(p, _ec.PointEdwards):
            return self.identity
        return p

    def add(self, p, q):
        return self._norm(p + q)

    def neg(self, p):
        p = self._norm(p)
        x, y = int(p.x()), int(p.y())
        return _ec.PointEdwards(self.curve, (-x) % self._p, y, 1,
                                (-x * y) % self._p, self.order)

    def mul(self, k: int, p):
        if k == 0:
            return self.identity
        if k < 0:
            return self._norm(self.neg(p) * (-k))
        return self._norm(p * k)

    def key(self, p):
        return bytes(self._norm(p).to_bytes())


def operators_for(curve_name: str):
    """The direct point operators for a curve name."""
    cls = EcdsaEdwardsOperators if curve_name in EDWARDS else TinyecOperators
    return cls(curve_name)


def _multiples(backend, bound: int):
    """``(m, u, v)`` for ``m = 1..bound`` through the library's batched arithmetic."""
    from elgamal_he.discrete_log import TABLE_BLOCK, _block_for, iter_multiples

    stepper = backend.stepper(backend.generator, _block_for(bound, TABLE_BLOCK))
    return iter_multiples(backend, stepper, bound)


class PointDictTable:
    """A dictionary from affine coordinates to the plaintext, both signs.

    The direct representation: one entry per plaintext in ``[-N, N]`` (zero is
    the identity and needs none), keyed by both coordinates of the point.
    """

    variant = "dict_points"

    def __init__(self, backend, bound: int):
        self.backend, self.bound = backend, bound
        prime = backend.field_prime
        table: Dict[Any, int] = {}
        for m, u, v in _multiples(backend, bound):
            table[(u, v)] = m
            table[(u, prime - v)] = -m
        self.table = table
        self.entries = len(table)

    def solve_signed(self, point) -> int:
        if self.backend.is_identity(point):
            return 0
        return self.table[self.backend.sym_coords(point)]


class KeyDictTable:
    """A dictionary keyed by the negation-invariant coordinate only.

    Uses the negation map but not the packed representation: one entry per
    magnitude, holding the magnitude and the parity that tells the signs apart.
    """

    variant = "dict_keys"

    def __init__(self, backend, bound: int):
        self.backend, self.bound = backend, bound
        table: Dict[Any, int] = {}
        for m, u, v in _multiples(backend, bound):
            table[u] = (m << 1) | (v & 1)
        self.table = table
        self.entries = len(table)

    def solve_signed(self, point) -> int:
        if self.backend.is_identity(point):
            return 0
        u, v = self.backend.sym_coords(point)
        hit = self.table[u]
        m = hit >> 1
        return m if (hit & 1) == (v & 1) else -m
