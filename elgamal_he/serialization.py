"""
Serialization helpers for curve points and ElGamal ciphertexts.

Canonical point encodings are per curve family:

* short-Weierstrass (P-256/P-384/P-521): SEC1, with the
  compressed form ``(0x02 if Y is even else 0x03) || X`` as the canonical
  wire form and the uncompressed form ``0x04 || X || Y`` also available.
  The point at infinity encodes as the single byte ``0x00``.
* Edwards (Ed25519/Ed448): the RFC 8032 encoding, which
  is the only point encoding those curves define, so ``compressed=False``
  is accepted and ignored on Edwards curves.  The identity encodes
  canonically as ``y = 1, x = 0`` and round-trips.

Ciphertexts (c1, c2) are two points, encoded back-to-back behind a two-byte
length for the first.  ``ciphertext_to_bytes`` is the canonical wire form.

Curve binding
-------------
Decoding always goes through a specific backend and rejects anything that is
not a valid point of that curve's prime-order subgroup, so bytes produced
under one curve cannot be silently reinterpreted under another: the five
supported configurations have pairwise distinct canonical point lengths
(33/49/67 bytes SEC1-compressed, 32/57 bytes RFC 8032), and anything that
survives the length check still has to satisfy the target curve's equation.

The structured forms (``ciphertext_to_dict`` / ``..._to_json``) additionally
carry an explicit, versioned curve/backend/encoding tag and refuse to decode
under a different one.  For self-describing raw bytes use
``ciphertext_to_tagged_bytes`` / ``tagged_bytes_to_ciphertext``.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Tuple

from .backends import POINT_ENCODING_VERSION, GroupBackend, resolve_backend
from .exceptions import SerializationError

Point = Any
Ciphertext = Tuple[Point, Point]

#: Version of the structured (dict/JSON/tagged-bytes) ciphertext envelope.
CIPHERTEXT_FORMAT_VERSION = 2

#: Magic prefix of the self-describing byte envelope.
_TAG_MAGIC = b"EGHE"

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _backend_of_point(point: Point) -> GroupBackend:
    curve = getattr(point, "curve", None)
    if curve is None:
        raise SerializationError(f"Cannot determine the curve of {point!r}")
    if callable(curve):  # python-ecdsa points expose curve() as a method
        curve = curve()
    return resolve_backend(curve)


def _as_backend(curve_or_backend) -> GroupBackend:
    try:
        return resolve_backend(curve_or_backend)
    except Exception as exc:
        raise SerializationError(
            f"Cannot resolve a curve backend from {curve_or_backend!r}"
        ) from exc


def point_to_bytes(point: Point, compressed: bool = True,
                    backend: Optional[GroupBackend] = None) -> bytes:
    """Serialize a curve point to its canonical encoding.

    SEC1 for Weierstrass points (compressed by default; the point at infinity
    becomes ``b'\\x00'``), RFC 8032 for Edwards points.
    """
    b = backend or _backend_of_point(point)
    return b.encode_point(point, compressed=compressed)


def bytes_to_point(curve, data: bytes) -> Point:
    """Deserialize canonical point bytes under ``curve``.

    ``curve`` may be a curve name, a backend, an ``ElGamalHE`` instance, or a
    native ``tinyec``/``ecdsa`` curve object.  Malformed or non-canonical
    encodings raise ``SerializationError``; well-formed encodings of points
    that are off-curve or outside the prime-order subgroup raise
    ``PointValidationError``.
    """
    return _as_backend(curve).decode_point(data)


def ciphertext_to_bytes(ct: Ciphertext, compressed: bool = True,
                         backend: Optional[GroupBackend] = None) -> bytes:
    """Canonical wire encoding of a ciphertext: ``len(c1) || c1 || c2``."""
    c1, c2 = ct
    b = backend or _backend_of_point(c1)
    b1 = b.encode_point(c1, compressed=compressed)
    b2 = b.encode_point(c2, compressed=compressed)
    return len(b1).to_bytes(2, "big") + b1 + b2


def bytes_to_ciphertext(curve, data: bytes) -> Ciphertext:
    b = _as_backend(curve)
    if len(data) < 3:
        raise SerializationError("Ciphertext encoding is too short")
    n1 = int.from_bytes(data[:2], "big")
    if n1 == 0 or n1 > len(data) - 2:
        raise SerializationError("Ciphertext encoding has an invalid c1 length")
    b1, b2 = data[2:2 + n1], data[2 + n1:]
    return b.decode_point(b1), b.decode_point(b2)


def ciphertext_to_hex(ct: Ciphertext, compressed: bool = True) -> str:
    return ciphertext_to_bytes(ct, compressed).hex()


def hex_to_ciphertext(curve, hex_str: str) -> Ciphertext:
    try:
        data = bytes.fromhex(hex_str)
    except ValueError as exc:
        raise SerializationError("Ciphertext hex string is malformed") from exc
    return bytes_to_ciphertext(curve, data)


def curve_tag(backend_or_curve) -> dict:
    """The versioned curve/backend/encoding tag embedded in structured forms."""
    b = _as_backend(backend_or_curve)
    return {
        "v": CIPHERTEXT_FORMAT_VERSION,
        "curve": b.name,
        "backend": b.backend,
        "encoding": b.point_encoding,
        "encoding_version": POINT_ENCODING_VERSION,
    }


def _check_tag(data: dict, backend: GroupBackend) -> None:
    expected = curve_tag(backend)
    for key, want in expected.items():
        got = data.get(key)
        if got != want:
            raise SerializationError(
                f"Ciphertext is tagged {key}={got!r}, expected {want!r}"
            )


def ciphertext_to_dict(ct: Ciphertext, compressed: bool = True) -> dict:
    """Structured form, tagged with the curve/backend it belongs to."""
    c1, c2 = ct
    b = _backend_of_point(c1)
    out = curve_tag(b)
    out["c1"] = b.encode_point(c1, compressed=compressed).hex()
    out["c2"] = b.encode_point(c2, compressed=compressed).hex()
    return out


def dict_to_ciphertext(curve, data: dict) -> Ciphertext:
    b = _as_backend(curve)
    if not isinstance(data, dict):
        raise SerializationError("Ciphertext dict must be a mapping")
    _check_tag(data, b)
    try:
        c1_hex, c2_hex = data["c1"], data["c2"]
    except KeyError as exc:
        raise SerializationError(f"Ciphertext dict is missing {exc}") from exc
    try:
        c1_raw, c2_raw = bytes.fromhex(c1_hex), bytes.fromhex(c2_hex)
    except (TypeError, ValueError) as exc:
        raise SerializationError("Ciphertext dict has malformed hex") from exc
    return b.decode_point(c1_raw), b.decode_point(c2_raw)


def ciphertext_to_json(ct: Ciphertext, compressed: bool = True) -> str:
    return json.dumps(ciphertext_to_dict(ct, compressed))


def json_to_ciphertext(curve, json_str: str) -> Ciphertext:
    try:
        payload = json.loads(json_str)
    except ValueError as exc:
        raise SerializationError("Ciphertext JSON is malformed") from exc
    return dict_to_ciphertext(curve, payload)


def ciphertext_to_tagged_bytes(ct: Ciphertext, compressed: bool = True) -> bytes:
    """Self-describing byte envelope: magic, version, curve name, ciphertext.

    Use this when the bytes have to travel without out-of-band knowledge of
    the curve.  ``ciphertext_to_bytes`` is the bare canonical form.
    """
    c1, _ = ct
    b = _backend_of_point(c1)
    name = b.name.encode("ascii")
    body = ciphertext_to_bytes(ct, compressed, backend=b)
    return (
        _TAG_MAGIC
        + bytes([CIPHERTEXT_FORMAT_VERSION, POINT_ENCODING_VERSION, len(name)])
        + name
        + body
    )


def tagged_bytes_to_ciphertext(data: bytes, curve=None) -> Ciphertext:
    """Decode a self-describing envelope, optionally pinning the expected curve."""
    if len(data) < 8 or data[:4] != _TAG_MAGIC:
        raise SerializationError("Not a tagged ciphertext envelope")
    version, encoding_version, name_len = data[4], data[5], data[6]
    if version != CIPHERTEXT_FORMAT_VERSION:
        raise SerializationError(
            f"Unsupported ciphertext envelope version {version}"
        )
    if encoding_version != POINT_ENCODING_VERSION:
        raise SerializationError(
            f"Unsupported point encoding version {encoding_version}"
        )
    name = data[7:7 + name_len].decode("ascii", errors="replace")
    b = _as_backend(name)
    if curve is not None:
        expected = _as_backend(curve)
        if expected.name != b.name or expected.backend != b.backend:
            raise SerializationError(
                f"Ciphertext is tagged for {b.name}, expected {expected.name}"
            )
    return bytes_to_ciphertext(b, data[7 + name_len:])


def public_key_to_hex(public_key: Point, compressed: bool = True) -> str:
    return point_to_bytes(public_key, compressed).hex()


def hex_to_public_key(curve, hex_str: str) -> Point:
    """Decode a public key, rejecting the identity.

    A public key of ``O`` would make every ciphertext trivially decryptable,
    so it is refused here rather than at first use.
    """
    b = _as_backend(curve)
    try:
        data = bytes.fromhex(hex_str)
    except ValueError as exc:
        raise SerializationError("Public key hex string is malformed") from exc
    point = b.decode_point(data)
    b.validate_point(point, allow_identity=False)
    return point


def private_key_to_hex(private_key: int, curve) -> str:
    """Fixed-width big-endian hex of a private scalar in ``1 .. n-1``."""
    b = _as_backend(curve)
    if isinstance(private_key, bool) or not isinstance(private_key, int):
        raise SerializationError("Private key must be an integer")
    if not 1 <= private_key < b.order:
        raise SerializationError("Private key is outside 1 .. n-1 for this curve")
    n_bytes = (b.order.bit_length() + 7) // 8
    return private_key.to_bytes(n_bytes, "big").hex()


def hex_to_private_key(hex_str: str, curve=None) -> int:
    """Parse a private scalar from hex.

    Zero, negative values and anything that is not plain hex are refused.
    Pass ``curve`` to also require the scalar to be below that curve's group
    order, which is what a key produced by :func:`private_key_to_hex` always
    satisfies.
    """
    if not isinstance(hex_str, str):
        raise SerializationError("Private key hex must be a string")
    # Stricter than bytes.fromhex, which tolerates embedded whitespace.
    if not hex_str or len(hex_str) % 2 or any(c not in _HEX_DIGITS for c in hex_str):
        raise SerializationError("Private key hex string is malformed")
    value = int(hex_str, 16)
    if value < 1:
        raise SerializationError("Private key must be a positive scalar")
    if curve is not None and value >= _as_backend(curve).order:
        raise SerializationError("Private key is outside 1 .. n-1 for this curve")
    return value
