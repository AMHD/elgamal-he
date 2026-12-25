"""
Optional disk caching for the lookup table.

Building a :class:`~elgamal_he.discrete_log.TableLookupSolver` costs one
batched point addition per plaintext magnitude.  The result depends only on
the curve and ``max_message``, so it can be computed once and reused.

File layout
-----------
::

    8 bytes   magic  b"EGHETBL\\0"
    4 bytes   little-endian length L of the header
    L bytes   header, UTF-8 JSON
    rest      the slot array: 2**table_bits unsigned 64-bit little-endian words

The header binds the file to the format version, the canonical curve
identifier, the backend, the key scheme, ``max_message`` and the table
layout, and carries a SHA-256 digest of the slot bytes.  Any mismatch raises
:class:`~elgamal_he.exceptions.CacheMismatchError`, so a table built for one
curve, one bound or one layout is never interpreted as another, and a
truncated or bit-flipped file is rejected before it is used.

Nothing is unpickled: reading a cache file parses a small JSON object and
copies fixed-width integers, so it cannot execute code.

What a cache file is trusted for
--------------------------------
The slots hold fingerprints, not points, and the solver confirms every
fingerprint match by recomputing ``m*G`` before it returns ``m``.  A cache
file therefore cannot change the *result* of a decryption: the worst a
damaged or maliciously crafted file can do is make lookups fail, or make
them slow.  The digest catches accidental corruption; it is not a
signature, because whoever can rewrite the table can rewrite the digest.
Keep cache files where only the decrypting party can write them, as you
would any other state of that process.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from array import array
from pathlib import Path
from typing import Any, Dict, Tuple

from .backends import POINT_ENCODING_VERSION, resolve_backend
from .exceptions import CacheMismatchError

#: Version of the on-disk layout; bumped whenever it changes incompatibly.
CACHE_FORMAT_VERSION = 3

MAGIC = b"EGHETBL\x00"

#: Largest header this reader will parse; real headers are a few hundred bytes.
_MAX_HEADER_BYTES = 1 << 16


def _expected_binding(curve_name: str, max_message: int) -> Dict[str, Any]:
    backend = resolve_backend(curve_name)
    return {
        "format_version": CACHE_FORMAT_VERSION,
        "curve": backend.name,
        "backend": backend.backend,
        "key_scheme": backend.cache_encoding,
        "point_encoding_version": POINT_ENCODING_VERSION,
        "max_message": max_message,
    }


def save_table(path, curve_name: str, max_message: int, table,
               layout: Dict[str, int]) -> None:
    """Write a table atomically, bound to its curve, bound and layout.

    ``table`` and ``layout`` are what
    :meth:`~elgamal_he.discrete_log.TableLookupSolver.export_table` and
    ``.layout()`` return.  The file appears under its final name only once it
    is complete, so an interrupted write never leaves a half-written cache
    behind.  Missing parent directories are created.
    """
    header = _expected_binding(curve_name, max_message)
    header.update({key: int(value) for key, value in layout.items()})
    header["byteorder"] = "little"
    header["sha256"] = hashlib.sha256(table).hexdigest()
    encoded = json.dumps(header, sort_keys=True).encode("utf-8")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                                    dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(MAGIC)
            handle.write(len(encoded).to_bytes(4, "little"))
            handle.write(encoded)
            handle.write(table)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_table(path, curve_name: str, max_message: int) -> Tuple[array, Dict[str, int]]:
    """Read a table, rejecting any binding mismatch or corruption.

    Returns ``(slots, layout)`` with ``slots`` an ``array('Q')``;
    :meth:`~elgamal_he.discrete_log.TableLookupSolver.from_exported_table`
    turns that back into a solver.  The slot words are read straight into a
    preallocated array, so loading needs no more memory than the table itself.
    """
    try:
        handle = open(path, "rb")
    except OSError as exc:
        raise CacheMismatchError(f"Cannot read cache file {path}: {exc}") from exc
    with handle:
        prefix = handle.read(len(MAGIC) + 4)
        if len(prefix) < len(MAGIC) + 4 or prefix[:len(MAGIC)] != MAGIC:
            raise CacheMismatchError("Not an elgamal-he table cache")
        header_len = int.from_bytes(prefix[len(MAGIC):], "little")
        if header_len > _MAX_HEADER_BYTES:
            raise CacheMismatchError("Cache file header is oversized")
        raw_header = handle.read(header_len)
        if len(raw_header) != header_len:
            raise CacheMismatchError("Cache file header is truncated")
        try:
            header = json.loads(raw_header.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise CacheMismatchError("Cache file header is not valid JSON") from exc
        if not isinstance(header, dict):
            raise CacheMismatchError("Cache file header is not an object")

        for key, want in _expected_binding(curve_name, max_message).items():
            got = header.get(key)
            if got != want:
                raise CacheMismatchError(
                    f"Cache file has {key}={got!r}, expected {want!r}"
                )
        if header.get("byteorder") != "little":
            raise CacheMismatchError("Cache file has an unsupported byte order")

        layout = {}
        for key in ("table_bits", "index_bits"):
            value = header.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 62:
                raise CacheMismatchError(f"Cache file has an invalid {key}")
            layout[key] = value
        # The bound fixes the layout, so check it before trusting the file
        # with an allocation of 2**table_bits words.
        expected_bits = max(4, (max_message + (max_message + 1) // 2).bit_length())
        if layout["table_bits"] != expected_bits:
            raise CacheMismatchError(
                f"Cache file has table_bits={layout['table_bits']}, "
                f"expected {expected_bits} for max_message={max_message}"
            )

        # ``array.fromfile`` would go through a temporary bytes object as
        # large as the table; ``readinto`` fills the array in place.
        slots = array("Q", [0]) * (1 << layout["table_bits"])
        view = memoryview(slots).cast("B")
        filled = 0
        while filled < len(view):
            count = handle.readinto(view[filled:])
            if not count:
                raise CacheMismatchError("Cache file is truncated")
            filled += count
        view.release()
        if handle.read(1):
            raise CacheMismatchError("Cache file has trailing data")

    if hashlib.sha256(slots).hexdigest() != header.get("sha256"):
        raise CacheMismatchError("Cache file is corrupted (checksum mismatch)")
    if sys.byteorder != "little":  # pragma: no cover - big-endian hosts
        slots.byteswap()
    return slots, layout


def cache_exists(path) -> bool:
    return Path(path).is_file()
