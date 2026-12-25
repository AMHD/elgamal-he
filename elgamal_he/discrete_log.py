"""
Strategies for recovering an integer message m from a curve point M = m*G.

ElGamal over elliptic curves encodes plaintext integers as curve points, so
decryption has to invert that mapping by solving a discrete logarithm that is
known to lie in ``[-max_message, max_message]``.  Two strategies are
provided, with the same interface, so ``ElGamalHE`` can use either:

``TableLookupSolver`` ("table")
    One entry per magnitude ``1..N``.  Setup is linear in ``N``; a lookup is a
    hash probe plus one point addition.  Memory is 8 bytes per slot of a
    packed open-addressing table (12 to 24 bytes per plaintext magnitude).

``BSGSSolver`` ("bsgs")
    Baby-step giant-step.  Setup and memory are ``O(sqrt N)``; a lookup costs
    up to about ``sqrt N`` giant steps, fewer the smaller ``|m|`` is.

Signed plaintexts through the negation map
------------------------------------------
Both solvers handle negative plaintexts without a second table and without a
second search.  ``-(m*G)`` and ``m*G`` share one coordinate (``x`` on a
short-Weierstrass curve, ``y`` on an Edwards curve), so a structure keyed by
that coordinate alone answers for ``+m`` and ``-m`` at once; the parity of
the other coordinate then says which of the two it was.  This is the
classical use of the negation map for interval discrete logarithms
(Galbraith and Ruprai, PKC 2010), applied here to both strategies:

* the table stores the ``N`` magnitudes ``1..N`` and serves ``2N + 1``
  plaintexts;
* BSGS stores ``sqrt(N) + 1`` baby steps ``0..s`` and covers the window
  ``[-s, s]`` with each giant step, so the whole signed interval needs at
  most about ``sqrt N`` giant steps.  Searching ``[0, N]`` and then the
  negated point would need up to ``2*sqrt(N)``, and translating the interval
  to ``[0, 2N]`` up to ``sqrt(2N)`` with a table ``sqrt 2`` times larger.

Giant steps are visited outwards from zero (windows 0, +1, -1, +2, -2, ...),
so recovery time grows with ``|m|`` and is independent of the sign.  It is
*not* independent of the plaintext: neither solver is constant-time.

Exact recovery from a fingerprint table
---------------------------------------
The lookup table does not store points.  Each slot of an ``array('Q')``
holds a fingerprint of the negation-invariant coordinate (as many of its
bits as fit next to the index) together with the magnitude ``m``.  A
fingerprint match is only a candidate: the solver recomputes ``m*G`` -- one
point addition, from a short list of anchor points -- and returns ``m`` only
if it equals the target exactly.  Recovery is therefore exact regardless of
fingerprint collisions, and a corrupted or malicious cached table can make
decryption fail but can never make it return a wrong plaintext.  Truncated
discrete-log tables are due to Chatzigiannis, Chalkias and Nikolaenko
(2021); the verification step is what keeps this one exact.

Batched arithmetic
------------------
Table construction, the baby steps and the giant steps all walk an
arithmetic progression of points.  They do so through a backend ``Stepper``
(:mod:`elgamal_he.backends.base`), which evaluates a block of equally spaced
points with a single field inversion.
"""

from __future__ import annotations

import math
import secrets
import sys
import time
from abc import ABC, abstractmethod
from array import array
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .backends import GroupBackend, resolve_backend
from .exceptions import CacheMismatchError, DecryptionError

#: Points per stepper block while filling a table or a baby-step table.
TABLE_BLOCK = 128
#: Half-width of a giant-step block.  Larger blocks amortize the per-block
#: inversion better but overshoot further when the answer is found early.
GIANT_BLOCK = 32
#: The table packs the magnitude next to a fingerprint in 64 bits; beyond
#: this many index bits there is too little fingerprint left (and a table of
#: that size would not fit in memory anyway).
MAX_TABLE_INDEX_BITS = 40

_NOT_FOUND = (
    "Discrete log not found within the max_message bound; wrong key, "
    "corrupted ciphertext, or plaintext out of range."
)


def _check_bound(max_message: int) -> int:
    if isinstance(max_message, bool) or not isinstance(max_message, int):
        raise TypeError(f"max_message must be an int, got {type(max_message).__name__}")
    if max_message < 1:
        raise ValueError(f"max_message must be >= 1, got {max_message}")
    return max_message


def _block_for(count: int, limit: int) -> int:
    """A stepper block size that does not dwarf a short progression."""
    return max(1, min(limit, count // 4))


def iter_multiples(backend: GroupBackend, stepper, count: int,
                   centers: Optional[List[Any]] = None) -> Iterator[Tuple[int, Any, int]]:
    """Yield ``(m, u, v)`` with ``(u, v) = backend.sym_coords(m*G)`` for ``m = 1..count``.

    ``stepper`` must step by the generator.  If ``centers`` is given, the
    block centres ``c * (2*block + 1) * G`` (``c >= 1``) are appended to it
    as they are produced.
    """
    block = stepper.block
    width = 2 * block + 1
    sym_coords = backend.sym_coords
    for m, point in enumerate(stepper.offsets, 1):
        if m > count:
            return
        u, v = sym_coords(point)
        yield m, u, v
    add, span = backend.add, stepper.span
    center, center_index = span, width
    while center_index - block <= count:
        if centers is not None:
            centers.append(center)
        m = center_index - block
        for u, v in stepper.sym_coords(center):
            if m > count:
                break
            yield m, u, v
            m += 1
        center = add(center, span)
        center_index += width


class DiscreteLogSolver(ABC):
    """Common interface for recovering m from M = m*G."""

    def __init__(self, curve, max_message: int):
        self.backend: GroupBackend = resolve_backend(curve)
        #: The native curve object of the backend (``tinyec`` curve or
        #: ``ecdsa`` Edwards curve), for code that reaches through to it.
        self.curve = self.backend.curve
        self.max_message = max_message

    @property
    def curve_name(self) -> str:
        return self.backend.name

    @abstractmethod
    def encode(self, m: int) -> Any:
        """Return the point m*G for a non-negative integer m."""

    @abstractmethod
    def solve(self, point: Any) -> int:
        """Return m such that m*G == point, for 0 <= m <= max_message.

        Raises DecryptionError if no such m is found.
        """

    def solve_signed(self, point: Any) -> int:
        """Return k such that k*G == point, for -max_message <= k <= max_message.

        Default (fallback) implementation for third-party solvers: try the
        non-negative range, then negate and retry.  Correct, but it does
        twice the work in the worst case; both built-in solvers override it
        with a single negation-aware search.
        """
        try:
            return self.solve(point)
        except DecryptionError:
            pass
        return -self.solve(self.backend.neg(point))

    def stats(self) -> Dict[str, Any]:
        """Size of the recovery state, for reports and benchmarks."""
        return {"strategy": self.name, "max_message": self.max_message}

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class TableLookupSolver(DiscreteLogSolver):
    """Exact recovery through a packed fingerprint table.

    See the module docstring.  Setup performs ``max_message`` batched point
    additions; a lookup probes an open-addressing table and verifies the
    candidate with one point addition.
    """

    name = "table"

    def __init__(self, curve, max_message: int, batch_size: int = 1000,
                 show_progress: bool = False, _slots: Optional[array] = None):
        super().__init__(curve, _check_bound(max_message))
        index_bits = max_message.bit_length()
        if index_bits > MAX_TABLE_INDEX_BITS:
            raise ValueError(
                f"max_message={max_message} is too large for the table strategy; "
                "use decode_strategy='bsgs'"
            )
        table_bits = max(4, (max_message + (max_message + 1) // 2).bit_length())
        self._index_bits = index_bits
        self._index_mask = (1 << index_bits) - 1
        self._table_bits = table_bits
        self._size = 1 << table_bits
        self._mask = self._size - 1
        self._fp_mask = (1 << (64 - index_bits)) - 1

        backend = self.backend
        self._block = _block_for(max_message, TABLE_BLOCK)
        self._width = 2 * self._block + 1
        self._stepper = backend.stepper(backend.generator, self._block)
        #: ``_centers[c] == c * _width * G``; with the stepper's offsets these
        #: anchors reproduce any ``m*G`` in one addition.
        self._centers: List[Any] = [backend.identity]

        if _slots is None:
            # Repetition allocates the zeroed table once, with no temporary.
            self._slots = array("Q", [0]) * self._size
            self._fill(batch_size, show_progress)
        else:
            if len(_slots) != self._size or _slots.typecode != "Q":
                raise CacheMismatchError("Cached table has the wrong size")
            self._slots = _slots
            self._rebuild_centers()

    # -- construction ---------------------------------------------------- #

    def _last_center(self) -> int:
        return (self.max_message + self._block) // self._width

    def _rebuild_centers(self) -> None:
        add, span = self.backend.add, self._stepper.span
        centers = self._centers
        for _ in range(self._last_center()):
            centers.append(add(centers[-1], span))

    def _fill(self, batch_size: int, show_progress: bool) -> None:
        backend = self.backend
        count = self.max_message
        if show_progress:
            print(f"[table] Precomputing {count} multiples on {backend.name}...")
        start = time.time()
        slots, mask = self._slots, self._mask
        table_bits, fp_mask, index_bits = self._table_bits, self._fp_mask, self._index_bits
        report_every = max(1, int(batch_size)) if show_progress and batch_size else 0
        for m, u, _v in iter_multiples(backend, self._stepper, count, self._centers):
            h = u & mask
            while slots[h]:
                h = (h + 1) & mask
            slots[h] = (((u >> table_bits) & fp_mask) << index_bits) | m
            if report_every and m % report_every == 0:
                elapsed = time.time() - start
                rate = m / elapsed if elapsed > 0 else 0.0
                eta = (count - m) / rate if rate > 0 else 0.0
                print(f"  {m}/{count} ({100 * m / count:.1f}%) - "
                      f"{rate:.0f} pts/s - ETA {eta:.0f}s")
        # iter_multiples only records the centres it needed for filling; the
        # last one may be missing when the final block was cut short.
        add, span = backend.add, self._stepper.span
        while len(self._centers) <= self._last_center():
            self._centers.append(add(self._centers[-1], span))
        if show_progress:
            print(f"[table] Done in {time.time() - start:.2f}s "
                  f"({count} entries, {8 * self._size / 1e6:.1f} MB)")

    # -- solver interface -------------------------------------------------- #

    def encode(self, m: int) -> Any:
        if not 0 <= m <= self.max_message:
            return self.backend.base_mul(m)
        center, remainder = divmod(m + self._block, self._width)
        return self._stepper.point(self._centers[center], remainder - self._block)

    def _lookup_coords(self, u: int, v: int) -> Optional[int]:
        """Signed lookup by coordinates; ``None`` when absent."""
        slots, mask = self._slots, self._mask
        index_bits, index_mask = self._index_bits, self._index_mask
        fingerprint = (u >> self._table_bits) & self._fp_mask
        sym_coords, encode, bound = self.backend.sym_coords, self.encode, self.max_message
        h = u & mask
        # The probe count is bounded so that even a table with no empty slot
        # (which only a damaged cache file could contain) cannot loop forever.
        for _ in range(self._size):
            entry = slots[h]
            if not entry:
                return None
            if entry >> index_bits == fingerprint:
                m = entry & index_mask
                if 1 <= m <= bound:
                    # A fingerprint match is only a candidate: confirm it
                    # against the real m*G before returning anything.
                    cu, cv = sym_coords(encode(m))
                    if cu == u:
                        return m if cv == v else -m
            h = (h + 1) & mask
        return None

    def solve_signed(self, point: Any) -> int:
        backend = self.backend
        if backend.is_identity(point):
            return 0
        u, v = backend.sym_coords(point)
        k = self._lookup_coords(u, v)
        if k is None:
            raise DecryptionError(_NOT_FOUND)
        return k

    def solve(self, point: Any) -> int:
        k = self.solve_signed(point)
        if k < 0:
            raise DecryptionError(
                "Discrete log resolved to a negative value; expected "
                f"[0, {self.max_message}]."
            )
        return k

    # -- reporting / persistence ------------------------------------------ #

    @property
    def table_entries(self) -> int:
        """Plaintext magnitudes covered, zero included."""
        return self.max_message + 1

    @property
    def table_bytes(self) -> int:
        return 8 * self._size

    def stats(self) -> Dict[str, Any]:
        info = super().stats()
        info.update({
            "table_entries": self.table_entries,
            "table_slots": self._size,
            "table_bytes": self.table_bytes,
            "fingerprint_bits": 64 - self._index_bits,
            "anchor_points": len(self._centers) + self._block,
        })
        return info

    def layout(self) -> Dict[str, int]:
        """Parameters that determine how the slot array is interpreted."""
        return {
            "table_bits": self._table_bits,
            "index_bits": self._index_bits,
        }

    def export_table(self):
        """The slot array as little-endian bytes, e.g. for disk caching.

        On little-endian hosts this is a read-only view of the live table
        (no copy; a 10**7-entry table is 134 MB); call ``bytes()`` on it if
        you need an independent snapshot.
        """
        if sys.byteorder != "little":  # pragma: no cover - big-endian hosts
            slots = array("Q", self._slots)
            slots.byteswap()
            return slots.tobytes()
        return memoryview(self._slots).cast("B").toreadonly()

    @classmethod
    def from_exported_table(cls, curve, max_message: int, table,
                             layout: Optional[Dict[str, int]] = None,
                             verify: str = "sample") -> "TableLookupSolver":
        """Rebuild a solver from :meth:`export_table` output.

        ``table`` is a bytes-like object of little-endian 64-bit words, or an
        ``array('Q')`` in native byte order (which is adopted, not copied).

        Every lookup re-derives its candidate from ``m*G``, so a damaged
        table cannot yield a wrong plaintext whatever ``verify`` says.
        ``verify`` only decides how early damage is noticed:

        ``"sample"`` (default)
            the magnitudes 1 and ``max_message`` plus a random sample, each
            with both signs, must be found.
        ``"full"``
            the table is rebuilt and compared word for word; costs one build.
        ``"none"``
            nothing is checked at load time.
        """
        if verify not in ("sample", "full", "none"):
            raise ValueError(
                f"verify must be 'sample', 'full' or 'none', got {verify!r}"
            )
        _check_bound(max_message)
        if isinstance(table, array) and table.typecode == "Q":
            slots = table
        else:
            slots = array("Q")
            try:
                slots.frombytes(table)
            except ValueError as exc:
                raise CacheMismatchError(
                    "Cached table is not a whole number of slots"
                ) from exc
            if sys.byteorder != "little":  # pragma: no cover - big-endian hosts
                slots.byteswap()
        solver = cls(curve, max_message, show_progress=False, _slots=slots)
        if layout is not None and dict(layout) != solver.layout():
            raise CacheMismatchError(
                f"Cached table layout {dict(layout)!r} does not match "
                f"{solver.layout()!r}"
            )
        if verify != "none":
            solver._verify(full=(verify == "full"))
        return solver

    def _verify(self, full: bool) -> None:
        backend = self.backend
        bound = self.max_message
        if full:
            # The fill order is deterministic, so an honest table is
            # word-for-word what a rebuild produces.
            fresh = TableLookupSolver(backend, bound)
            if fresh._slots != self._slots:
                raise CacheMismatchError(
                    f"Table differs from a freshly built one on {backend.name}"
                )
            return
        for m in verification_sample(bound):
            point = backend.base_mul(m)
            try:
                ok = (self.solve_signed(point) == m
                      and self.solve_signed(backend.neg(point)) == -m)
            except DecryptionError:
                ok = False
            if not ok:
                raise CacheMismatchError(
                    f"Table entry for m={m} is missing or wrong on {backend.name}"
                )


#: Magnitudes checked, with both signs, by a default cache load.
DEFAULT_SAMPLE_SIZE = 16


def verification_sample(max_message: int, size: int = DEFAULT_SAMPLE_SIZE) -> List[int]:
    """Magnitudes a sampled table check looks up: 1, ``max_message`` and a
    fresh random sample.  The sample is drawn from the OS random source, so
    which entries are checked cannot be predicted from the file."""
    if max_message <= size:
        return list(range(1, max_message + 1))
    picks = {1, max_message}
    while len(picks) < size:
        picks.add(secrets.randbelow(max_message) + 1)
    return sorted(picks)


class BSGSSolver(DiscreteLogSolver):
    """Baby-step giant-step over the signed range, using the negation map.

    With ``s = isqrt(N)`` and ``w = 2*s + 1``, every plaintext is uniquely
    ``k = i*w + j`` with ``|j| <= s``.  The baby table holds the
    negation-invariant coordinate of ``j*G`` for ``0 <= j <= s``; a giant
    step tests whether ``M - i*W`` (``W = w*G``) is ``+-j*G`` for some stored
    ``j``.  Windows are visited outwards from ``i = 0``.
    """

    name = "bsgs"

    def __init__(self, curve, max_message: int, show_progress: bool = False):
        super().__init__(curve, _check_bound(max_message))
        backend = self.backend
        start = time.time()
        half = math.isqrt(max_message)
        self._half = half
        self._width = 2 * half + 1
        #: Largest |i| any in-range plaintext needs.
        self._max_index = -(-(max_message - half) // self._width) if max_message > half else 0
        if show_progress:
            print(f"[bsgs] Precomputing {half + 1} baby steps on {backend.name} "
                  f"(covers +-{max_message} in <= {2 * self._max_index + 1} windows)...")

        identity_u, _ = backend.sym_coords(backend.identity)
        baby: Dict[Any, int] = {identity_u: 0}
        stepper = backend.stepper(backend.generator, _block_for(half, TABLE_BLOCK))
        for m, u, v in iter_multiples(backend, stepper, half):
            baby[u] = (m << 1) | (v & 1)
        self._baby = baby

        self._giant = None
        self._max_block = 0
        if self._max_index > 0:
            # A block is evaluated whole, so a hit near its start wastes the
            # rest.  Keeping blocks small relative to the number of windows
            # bounds that overshoot for short searches; long searches get the
            # full block and its better amortization.
            block = max(1, min(GIANT_BLOCK, self._max_index // 8))
            self._giant = backend.stepper(backend.base_mul(self._width), block)
            self._giant_width = 2 * block + 1
            self._neg_span = backend.neg(self._giant.span)
            if self._max_index > block:
                self._max_block = -(-(self._max_index - block) // self._giant_width)
        if show_progress:
            print(f"[bsgs] Done in {time.time() - start:.2f}s "
                  f"({len(self._baby)} baby steps)")

    def encode(self, m: int) -> Any:
        return self.backend.base_mul(m)

    def solve(self, point: Any) -> int:
        k = self.solve_signed(point)
        if k < 0:
            raise DecryptionError(
                "Discrete log resolved to a negative value; expected "
                f"[0, {self.max_message}]."
            )
        return k

    def _scan(self, center: Any, block_index: int) -> Optional[int]:
        """Test the giant-step candidates ``center + j*W`` for one block."""
        giant, baby = self._giant, self._baby
        get = baby.get
        for position, key in enumerate(giant.sym_keys(center)):
            hit = get(key)
            if hit is None:
                continue
            offset = position - giant.block
            # center = M - block_index*giant_width*W, so this candidate is
            # M - i*W with:
            i = block_index * self._giant_width - offset
            _u, v = self.backend.sym_coords(giant.point(center, offset))
            j = hit >> 1
            if (hit & 1) != (v & 1):
                j = -j
            k = i * self._width + j
            if -self.max_message <= k <= self.max_message:
                return k
            # The discrete log is unique, so no other window can hold an
            # in-range answer for this point.
            raise DecryptionError(_NOT_FOUND)
        return None

    def solve_signed(self, point: Any) -> int:
        backend = self.backend
        u, v = backend.sym_coords(point)
        hit = self._baby.get(u)
        if hit is not None:                      # |k| <= s: no giant step at all
            j = hit >> 1
            k = j if (hit & 1) == (v & 1) else -j
            if -self.max_message <= k <= self.max_message:
                return k
            raise DecryptionError(_NOT_FOUND)
        if self._giant is None:
            raise DecryptionError(_NOT_FOUND)

        k = self._scan(point, 0)
        if k is not None:
            return k
        add = backend.add
        span, neg_span = self._giant.span, self._neg_span
        forward = backward = point
        for block_index in range(1, self._max_block + 1):
            forward = add(forward, neg_span)     # M - c*giant_width*W
            k = self._scan(forward, block_index)
            if k is not None:
                return k
            backward = add(backward, span)       # M + c*giant_width*W
            k = self._scan(backward, -block_index)
            if k is not None:
                return k
        raise DecryptionError(_NOT_FOUND)

    def stats(self) -> Dict[str, Any]:
        info = super().stats()
        info.update({
            "baby_steps": len(self._baby),
            "window": self._width,
            "max_giant_steps": 2 * self._max_index + 1,
        })
        return info


def make_solver(strategy: str, curve, max_message: int,
                 show_progress: bool = False, batch_size: int = 1000) -> DiscreteLogSolver:
    """Factory for the two built-in strategies."""
    if strategy == "table":
        return TableLookupSolver(curve, max_message, batch_size, show_progress)
    if strategy == "bsgs":
        return BSGSSolver(curve, max_message, show_progress)
    raise ValueError(f"Unknown decode_strategy: {strategy!r} (use 'table' or 'bsgs')")
