"""
ElGamalHE: additively homomorphic ElGamal encryption over elliptic curves.

Supports:
  * homomorphic addition and subtraction of ciphertexts
  * homomorphic multiplication of a ciphertext by a known plaintext scalar
  * homomorphic addition of a known plaintext constant
  * ciphertext re-randomization
  * signed integer plaintexts in [-max_message, max_message]
  * pluggable discrete-log recovery strategy ('table' or 'bsgs')
  * optional on-disk caching of the lookup table

This scheme is *partially* homomorphic: it supports addition (and, by
extension, scalar multiplication and subtraction) but not multiplication of
two encrypted values. Typical uses are private aggregation, sums and
averages, and encrypted distance computations.

Curves
------
Five configurations are supported as first-class curves::

    secp256r1  secp384r1  secp521r1  Ed25519  Ed448

Any other curve in tinyec's registry (``secp224r1``, the ``brainpoolP*``
curves, ...) also works.

Ed25519 and Ed448 are the NIST-specified Edwards25519/Edwards448 curves:
FIPS 186-5 standardizes EdDSA over them and SP 800-186 lists both, with
NIST-approved usage restricted to EdDSA.  Instantiating this ElGamal
construction over them is a research instantiation and is **not** a
FIPS-approved ElGamal mode.

The scheme is the same on every curve::

    Q  = xG
    C1 = rG
    C2 = mG + rQ
    M  = C2 - xC1

with private keys ``x`` and encryption randomness ``r`` drawn uniformly from
``1 .. n-1``, ``n`` being the order of the standard base point.  On the
Edwards curves that is the prime order of the base-point subgroup; EdDSA's
seed expansion and clamping are not used, because this is ElGamal in that
prime-order subgroup, not EdDSA.
"""

from __future__ import annotations

import operator
import secrets
import warnings
from typing import Any, List, Optional, Sequence, Tuple

from . import cache as cache_module
from .backends import GroupBackend, get_backend
from .discrete_log import DiscreteLogSolver, TableLookupSolver, make_solver
from .exceptions import (
    CacheMismatchError,
    DecryptionError,
    ElGamalHEError,
    MessageOutOfRangeError,
    PointValidationError,
)

Point = Any
Ciphertext = Tuple[Point, Point]

DEFAULT_MAX_MESSAGE = 40000
DEFAULT_BATCH_SIZE = 1000

_STRATEGIES = ("table", "bsgs")


def _as_int(value: Any, what: str) -> int:
    """Accept exact integers (``int``, NumPy integers, ...), nothing else.

    A float that happens to be integral is refused too: silently encrypting
    ``7.0`` as ``7`` hides exactly the rounding decision that
    :mod:`elgamal_he.fixed_point` exists to make explicit.
    """
    try:
        return operator.index(value)
    except TypeError:
        hint = ("; use elgamal_he.fixed_point for real-valued data"
                if what in ("message", "scalar", "constant") else "")
        raise TypeError(
            f"{what} must be an integer, got {type(value).__name__}{hint}"
        ) from None


class ElGamalHE:
    """Additively homomorphic ElGamal encryption over a configurable elliptic curve."""

    def __init__(
        self,
        curve_name: str = "secp256r1",
        max_message: int = DEFAULT_MAX_MESSAGE,
        decode_strategy: str = "table",
        show_progress: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        cache_path: Optional[str] = None,
        cache_verify: str = "sample",
    ):
        """
        Args:
            curve_name: 'secp256r1', 'secp384r1', 'secp521r1', 'Ed25519' or
                'Ed448'; case-insensitive aliases such as 'p-256', 'ed25519'
                and 'Edwards448' are accepted and normalized. Any other curve
                name in tinyec's registry (e.g. 'secp224r1',
                'brainpoolP256r1') also works.
            max_message: Largest plaintext magnitude N. Plaintexts, and every
                homomorphic result that is to be decrypted, must lie in
                [-N, N].
            decode_strategy: 'table' (linear setup, about 12-24 bytes of
                memory per magnitude, near-constant decryption) or 'bsgs'
                (square-root setup and memory, decryption cost growing with
                the plaintext magnitude up to about sqrt(N) steps).
            show_progress: Print precomputation progress to stdout.
            batch_size: Progress-reporting granularity for the 'table' strategy.
            cache_path: With decode_strategy='table', load the table from
                this file if it is present and valid; otherwise build it and
                write it there for next time.
            cache_verify: How much of a cached table to check when loading:
                'sample' (default), 'full' or 'none'.  Decryption results are
                exact in all three cases; see :mod:`elgamal_he.cache`.
        """
        self.backend_impl: GroupBackend = get_backend(curve_name)
        #: Canonical curve identifier; metadata and serialization use this,
        #: not whatever alias the caller passed in.
        self.curve_name = self.backend_impl.name
        #: The native curve object of the active backend, for callers that
        #: reach through to the underlying library.
        self.curve = self.backend_impl.curve

        max_message = _as_int(max_message, "max_message")
        if max_message < 1:
            raise ValueError(f"max_message must be >= 1, got {max_message}")
        if 2 * max_message + 1 >= self.backend_impl.order:
            raise ValueError("max_message must be far below the group order")
        if decode_strategy not in _STRATEGIES:
            raise ValueError(
                f"Unknown decode_strategy: {decode_strategy!r} (use 'table' or 'bsgs')"
            )
        if cache_verify not in ("sample", "full", "none"):
            raise ValueError(
                f"cache_verify must be 'sample', 'full' or 'none', got {cache_verify!r}"
            )
        if cache_path is not None and decode_strategy != "table":
            raise ValueError(
                "cache_path only applies to decode_strategy='table'; "
                "the 'bsgs' strategy has no state worth caching"
            )

        self.max_message = max_message
        self.decode_strategy = decode_strategy
        self._cache_path = cache_path
        self._cache_verify = cache_verify
        #: True if the solver state was read from ``cache_path`` rather than built.
        self.loaded_from_cache = False
        self.solver: DiscreteLogSolver = self._build_solver(show_progress, batch_size)

    def _build_solver(self, show_progress: bool, batch_size: int) -> DiscreteLogSolver:
        path = self._cache_path
        if path is None:
            return make_solver(self.decode_strategy, self.backend_impl, self.max_message,
                               show_progress, batch_size)

        if cache_module.cache_exists(path):
            try:
                table, layout = cache_module.load_table(
                    path, self.curve_name, self.max_message
                )
                solver = TableLookupSolver.from_exported_table(
                    self.backend_impl, self.max_message, table,
                    layout=layout, verify=self._cache_verify,
                )
                self.loaded_from_cache = True
                if show_progress:
                    print(f"[cache] Loaded precomputed table from {path}")
                return solver
            except CacheMismatchError as exc:
                # Wrong curve/bound/layout, truncated or corrupted: rebuild.
                if show_progress:
                    print(f"[cache] Ignoring cache ({exc}); recomputing...")

        solver = make_solver("table", self.backend_impl, self.max_message,
                             show_progress, batch_size)
        try:
            cache_module.save_table(
                path, self.curve_name, self.max_message,
                solver.export_table(), solver.layout(),
            )
            if show_progress:
                print(f"[cache] Saved precomputed table to {path}")
        except OSError as exc:
            # The table is built and usable; failing to persist it must not
            # throw the work away.
            warnings.warn(
                f"Could not write table cache to {path}: {exc}", RuntimeWarning,
                stacklevel=3,
            )
        return solver

    def __repr__(self) -> str:
        return (f"ElGamalHE(curve_name={self.curve_name!r}, "
                f"max_message={self.max_message}, "
                f"decode_strategy={self.decode_strategy!r})")

    # ------------------------------------------------------------------ #
    # Key generation
    # ------------------------------------------------------------------ #

    def generate_keypair(self) -> Tuple[int, Point]:
        """Return (private_key, public_key).

        The private key is uniform in [1, n-1] and the public key is x*G, on
        every backend.  On the Edwards curves this is *not* an EdDSA key:
        there is no seed hashing and no clamping, because the group here is
        the prime-order subgroup generated by G.
        """
        private_key = secrets.randbelow(self.backend_impl.order - 1) + 1
        public_key = self.backend_impl.base_mul(private_key)
        return private_key, public_key

    # ------------------------------------------------------------------ #
    # Encryption / decryption
    # ------------------------------------------------------------------ #

    def _check_range(self, message: int) -> None:
        if message < -self.max_message or message > self.max_message:
            raise MessageOutOfRangeError(message, self.max_message)

    def _encode(self, value: int) -> Point:
        """The point value*G for any integer, negative values included."""
        if value >= 0:
            return self.solver.encode(value)
        return self.backend_impl.neg(self.solver.encode(-value))

    def validate_public_key(self, public_key: Point) -> None:
        """Raise unless ``public_key`` is a usable public key.

        It must be a point of the prime-order subgroup and must not be the
        identity: encrypting to the identity would make ``C2 = mG``, which
        anyone can decrypt.

        ``encrypt`` itself only refuses the identity, because the full check
        costs a scalar multiplication on the Edwards curves.  Call this once
        for any public key that did not come from ``generate_keypair`` or
        from :func:`elgamal_he.serialization.hex_to_public_key`, which
        validates on decode.
        """
        self.backend_impl.validate_point(public_key, allow_identity=False)

    def encrypt(self, public_key: Point, message: int) -> Ciphertext:
        """Encrypt a signed integer in [-max_message, max_message]."""
        message = _as_int(message, "message")
        self._check_range(message)
        backend = self.backend_impl
        if backend.is_identity(public_key):
            raise PointValidationError(
                "The public key is the group identity; a ciphertext under it "
                "would not hide the plaintext"
            )
        r = secrets.randbelow(backend.order - 1) + 1
        c1 = backend.base_mul(r)
        c2 = backend.add(self._encode(message), backend.scalar_mul(r, public_key))
        return (c1, c2)

    def decrypt(self, private_key: int, ciphertext: Ciphertext) -> int:
        """Decrypt a ciphertext back to a signed integer.

        Raises :class:`~elgamal_he.exceptions.DecryptionError` if the result
        is not in [-max_message, max_message]: a wrong key, a corrupted
        ciphertext, or homomorphic operations that left the configured range.

        Homomorphic evaluation can legitimately collapse ``c1`` to the group
        identity, for example after multiplying a ciphertext by zero or
        subtracting a ciphertext from itself; then x * O = O and M = c2.
        The identity test is the backend's, never a coordinate convention.
        """
        private_key = _as_int(private_key, "private_key")
        backend = self.backend_impl
        c1, c2 = ciphertext
        if backend.is_identity(c1):
            M = c2
        else:
            M = backend.add(c2, backend.neg(backend.scalar_mul(private_key, c1)))

        try:
            return self.solver.solve_signed(M)
        except DecryptionError as exc:
            raise DecryptionError(
                "Could not decrypt: wrong key, corrupted ciphertext, or "
                "plaintext outside [-max_message, max_message]."
            ) from exc

    def encrypt_vector(self, public_key: Point, messages: Sequence[int]) -> List[Ciphertext]:
        """Encrypt a list of integers (e.g. coordinates), one ciphertext per entry."""
        return [self.encrypt(public_key, m) for m in messages]

    def decrypt_vector(self, private_key: int, ciphertexts: Sequence[Ciphertext]) -> List[int]:
        return [self.decrypt(private_key, ct) for ct in ciphertexts]

    # ------------------------------------------------------------------ #
    # Homomorphic operations
    # ------------------------------------------------------------------ #

    def add(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """Enc(m1) + Enc(m2) -> Enc(m1 + m2)."""
        add = self.backend_impl.add
        c1_1, c2_1 = ct1
        c1_2, c2_2 = ct2
        return (add(c1_1, c1_2), add(c2_1, c2_2))

    def subtract(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """Enc(m1) - Enc(m2) -> Enc(m1 - m2)."""
        backend = self.backend_impl
        add, neg = backend.add, backend.neg
        c1_1, c2_1 = ct1
        c1_2, c2_2 = ct2
        return (add(c1_1, neg(c1_2)), add(c2_1, neg(c2_2)))

    def scalar_multiply(self, ct: Ciphertext, scalar: int) -> Ciphertext:
        """k * Enc(m) -> Enc(k * m), for a known (unencrypted) integer scalar k."""
        scalar = _as_int(scalar, "scalar")
        scalar_mul = self.backend_impl.scalar_mul
        c1, c2 = ct
        return (scalar_mul(scalar, c1), scalar_mul(scalar, c2))

    def add_constant(self, ct: Ciphertext, constant: int) -> Ciphertext:
        """Enc(m) + k -> Enc(m + k), for a known (unencrypted) integer k.

        Only c2 changes; no public key or randomness is needed since k is
        not secret.  ``k`` itself may exceed ``max_message`` as long as the
        result that is eventually decrypted does not.
        """
        constant = _as_int(constant, "constant")
        c1, c2 = ct
        return (c1, self.backend_impl.add(c2, self._encode(constant)))

    def re_randomize(self, public_key: Point, ct: Ciphertext) -> Ciphertext:
        """Re-randomize a ciphertext (adds Enc(0) with fresh randomness).

        Produces a ciphertext that decrypts to the same plaintext but is
        unlinkable to the original -- useful when handing off intermediate
        homomorphic results to a party that shouldn't be able to correlate
        them with earlier ciphertexts.
        """
        zero_ct = self.encrypt(public_key, 0)
        return self.add(ct, zero_ct)

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        backend = self.backend_impl
        stats = {
            "curve": self.curve_name,
            "display_name": backend.display_name,
            "family": backend.family,
            "backend": backend.backend,
            "arithmetic": backend.arithmetic,
            "field_bits": backend.field_bits,
            "order_bits": backend.order_bits,
            "cofactor": backend.cofactor,
            "point_encoding": backend.point_encoding,
            "max_message": self.max_message,
            "decode_strategy": self.decode_strategy,
        }
        for key, value in self.solver.stats().items():
            stats.setdefault(key, value)
        stats.pop("strategy", None)
        return stats


__all__ = ["ElGamalHE", "Ciphertext", "ElGamalHEError"]
