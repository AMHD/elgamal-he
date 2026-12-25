"""Curve/backend registry.

Canonical curve identifiers::

    secp256r1  secp384r1  secp521r1  Ed25519  Ed448

Case-insensitive aliases are accepted on input, but everything that is
recorded, serialized or compared uses the canonical spelling above.
"""

from __future__ import annotations

from typing import Dict

from ..exceptions import UnsupportedCurveError
from .base import POINT_ENCODING_VERSION, GroupBackend, Stepper
from .edwards import EDWARDS_CURVES, EdwardsBackend
from .weierstrass import WeierstrassBackend

#: The five curves supported as first-class configurations.
CANONICAL_CURVES = ("secp256r1", "secp384r1", "secp521r1", "Ed25519", "Ed448")

_ALIASES = {
    "secp256r1": "secp256r1",
    "p-256": "secp256r1",
    "p256": "secp256r1",
    "prime256v1": "secp256r1",
    "nist256p": "secp256r1",
    "secp384r1": "secp384r1",
    "p-384": "secp384r1",
    "p384": "secp384r1",
    "nist384p": "secp384r1",
    "secp521r1": "secp521r1",
    "p-521": "secp521r1",
    "p521": "secp521r1",
    "nist521p": "secp521r1",
    "ed25519": "Ed25519",
    "edwards25519": "Ed25519",
    "curve25519-edwards": "Ed25519",
    "ed448": "Ed448",
    "edwards448": "Ed448",
    "goldilocks": "Ed448",
}


def canonical_curve_name(curve_name: str) -> str:
    """Normalize a user-supplied curve identifier.

    Names not in the alias table are passed through unchanged, so any other
    curve in tinyec's registry can be used under its registry name.
    """
    if not isinstance(curve_name, str):
        raise UnsupportedCurveError(f"Curve name must be a string, got {curve_name!r}")
    return _ALIASES.get(curve_name.strip().lower(), curve_name)


_CACHE: Dict[str, GroupBackend] = {}


def get_backend(curve_name: str) -> GroupBackend:
    """Return the backend for a curve identifier.

    Backends are immutable and stateless apart from cached curve parameters,
    so one instance per curve is shared.
    """
    name = canonical_curve_name(curve_name)
    backend = _CACHE.get(name)
    if backend is not None:
        return backend
    if name in EDWARDS_CURVES:
        backend = EdwardsBackend(name)
    else:
        backend = WeierstrassBackend(name)
    _CACHE[name] = backend
    return backend


def resolve_backend(curve_or_backend) -> GroupBackend:
    """Accept a backend, a curve name, an ``ElGamalHE``, or a native curve object."""
    if isinstance(curve_or_backend, GroupBackend):
        return curve_or_backend
    if isinstance(curve_or_backend, str):
        return get_backend(curve_or_backend)
    backend = getattr(curve_or_backend, "backend_impl", None)
    if isinstance(backend, GroupBackend):
        return backend
    # A native tinyec curve object.
    name = getattr(curve_or_backend, "name", None)
    if isinstance(name, str):
        return get_backend(name)
    # A native ecdsa CurveEdTw object.
    for canonical in EDWARDS_CURVES:
        candidate = get_backend(canonical)
        if getattr(candidate, "curve", None) == curve_or_backend:
            return candidate
    raise UnsupportedCurveError(
        f"Cannot resolve a curve backend from {curve_or_backend!r}"
    )


__all__ = [
    "CANONICAL_CURVES",
    "POINT_ENCODING_VERSION",
    "GroupBackend",
    "Stepper",
    "WeierstrassBackend",
    "EdwardsBackend",
    "canonical_curve_name",
    "get_backend",
    "resolve_backend",
]
