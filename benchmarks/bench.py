#!/usr/bin/env python3
"""Benchmark harness for elgamal-he (Raspberry Pi campaign of the paper).

Design
------
* Every measured configuration (one curve, recovery strategy, plaintext
  bound and replicate) runs in a **fresh Python process**.  Solver setup and
  memory are therefore isolated, and the process is the statistical unit:
  the analysis first takes the median of the technical repetitions inside a
  process and then summarizes across processes.
* The coordinator interleaves configurations in a seeded random order inside
  each replicate, so slow drift (temperature, frequency scaling) is not
  confounded with the configuration.
* Plaintext workloads are derived from (seed, replicate, bound) only, so
  every curve and strategy decrypts the same messages.
* Only raw observations are written (CSV, one row per timed call) together
  with the machine state.  Summaries and figures are produced separately by
  ``analyze.py``; nothing here needs more than the standard library.

Sub-commands
------------
``run``         measure setup, operations and decryption for a grid
``cache``       measure building, saving and loading a cached table
``signed-bsgs`` compare three ways of searching a signed interval
``tables``      compare lookup-table representations (dictionaries, packed)
``primitives``  time the group primitives, and the underlying libraries'
                own point operators for comparison
``info``        print the machine/software description as JSON

Example::

    python benchmarks/bench.py run --out results/pi --campaign curves \
        --curves secp256r1 secp384r1 secp521r1 Ed25519 Ed448 \
        --strategies table bsgs --bounds 100000 --reps 7
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ALL_CURVES = ["secp256r1", "secp384r1", "secp521r1", "Ed25519", "Ed448"]

SCHEMAS: Dict[str, List[str]] = {
    "setup": ["mode", "setup_ns", "warmup_ns", "rss_before_kb", "rss_after_kb",
              "hwm_before_kb", "hwm_after_kb", "state_bytes", "state_entries",
              "cache_bytes", "temp_before_c", "temp_after_c"],
    "ops": ["operation", "iteration", "latency_ns"],
    "decrypt": ["workload", "sample", "message", "latency_ns"],
    "sizes": ["compressed_bytes", "uncompressed_bytes", "tagged_bytes",
              "public_key_bytes", "private_key_bytes"],
    "signed_bsgs": ["variant", "table_entries", "sample", "message", "probes",
                    "latency_ns"],
    "primitives": ["primitive", "iteration", "latency_ns"],
    "tables": ["variant", "entries", "build_ns", "rss_before_kb", "rss_after_kb",
               "hwm_before_kb", "hwm_after_kb", "sample", "message", "latency_ns"],
}
COMMON = ["campaign", "impl", "gmpy2", "curve", "strategy", "bound", "replicate"]
JOB_FIELDS = ["campaign", "index", "started", "elapsed_s", "returncode", "job",
              "temp_c", "freq_khz", "throttled", "load1"]
ERROR_FIELDS = ["campaign", "job", "returncode", "error"]


# --------------------------------------------------------------------------- #
# Machine state
# --------------------------------------------------------------------------- #

def _read(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return None


def temperature_c() -> Optional[float]:
    raw = _read("/sys/class/thermal/thermal_zone0/temp")
    try:
        value = float(raw) if raw else None
    except ValueError:
        return None
    if value is None:
        return None
    return value / 1000.0 if value > 500 else value


def _status_kb(field: str) -> Optional[int]:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def rss_kb() -> Optional[int]:
    return _status_kb("VmRSS")


def hwm_kb() -> Optional[int]:
    value = _status_kb("VmHWM")
    if value is not None:
        return value
    try:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ValueError, OSError):
        return None


def _vcgencmd(*args: str) -> Optional[str]:
    exe = shutil.which("vcgencmd")
    if not exe:
        return None
    try:
        done = subprocess.run([exe, *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def machine_state() -> Dict[str, Any]:
    throttled = _vcgencmd("get_throttled")
    return {
        "temp_c": temperature_c(),
        "freq_khz": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
        "throttled": throttled.split("=")[-1] if throttled else None,
        "load1": (_read("/proc/loadavg") or "").split(" ")[0] or None,
    }


def _version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes(repo_root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for folder in ("elgamal_he", "benchmarks"):
        for path in sorted((repo_root / folder).rglob("*.py")):
            out[str(path.relative_to(repo_root))] = _sha256(path)
    return out


def source_identity(repo_root: Path) -> str:
    """One digest over the measured sources (library and harness)."""
    digest = hashlib.sha256()
    for name, value in sorted(source_hashes(repo_root).items()):
        digest.update(f"{name}\0{value}\n".encode())
    return digest.hexdigest()


def environment(repo_root: Path) -> Dict[str, Any]:
    os_release: Dict[str, str] = {}
    for line in (_read("/etc/os-release") or "").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            os_release[key] = value.strip().strip('"')
    meminfo = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")):
            key, value = line.split(":", 1)
            meminfo[key] = value.strip()
    revision = None
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.lower().startswith("revision") and ":" in line:
            revision = line.split(":", 1)[1].strip()
    governors = sorted({
        _read(str(cpu / "cpufreq" / "scaling_governor")) or "?"
        for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*")
    })
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
        "model": (_read("/proc/device-tree/model") or "").replace("\x00", "") or None,
        "revision": revision,
        "machine": platform.machine(),
        "kernel": platform.release(),
        "os": os_release.get("PRETTY_NAME"),
        "cpu_count": os.cpu_count(),
        "memory": meminfo,
        "python": platform.python_version(),
        "python_build": sys.version,
        "packages": {name: _version(name) for name in ("tinyec", "ecdsa", "gmpy2", "elgamal-he")},
        "cpu_governors": governors,
        "cpu_max_khz": _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
        "state": machine_state(),
        "clock_arm": _vcgencmd("measure_clock", "arm"),
        "source_identity": source_identity(repo_root),
        "source_hashes": source_hashes(repo_root),
    }


# --------------------------------------------------------------------------- #
# Workloads
# --------------------------------------------------------------------------- #

def uniform_messages(bound: int, count: int, seed: int) -> List[int]:
    """Sign-balanced plaintexts with magnitudes uniform in [1, bound].

    Each magnitude appears with both signs; an odd count adds a zero.
    """
    rng = random.Random(seed)
    values: List[int] = [0] if count % 2 else []
    while len(values) < count:
        magnitude = rng.randint(1, bound)
        values.extend((magnitude, -magnitude))
    values = values[:count]
    rng.shuffle(values)
    return values


def small_messages(bound: int, count: int, seed: int) -> List[int]:
    """Plaintexts with |m| <= min(100, bound): counters, differences, flags."""
    rng = random.Random(seed ^ 0x5EED)
    limit = min(100, bound)
    return [rng.randint(-limit, limit) for _ in range(count)]


def timed(fn) -> Tuple[int, Any]:
    start = time.perf_counter_ns()
    value = fn()
    return time.perf_counter_ns() - start, value


# --------------------------------------------------------------------------- #
# Workers (run in a fresh process; print one JSON object)
# --------------------------------------------------------------------------- #

def _load(repo_root: str):
    root = str(Path(repo_root).resolve())
    for entry in (root, str(Path(root) / "benchmarks")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import elgamal_he  # noqa: F401
    from elgamal_he import ElGamalHE as cls
    from elgamal_he._arith import HAVE_GMPY2
    origin = str(Path(elgamal_he.__file__).resolve())
    if not origin.startswith(root):
        raise SystemExit(f"elgamal_he imported from {origin}, expected under {root}")
    return cls, HAVE_GMPY2


def _state_size(he) -> Tuple[Optional[int], Optional[int]]:
    stats = he.solver.stats()
    if "table_bytes" in stats:
        return stats["table_bytes"], stats["table_entries"]
    return None, stats.get("baby_steps")


def worker_run(job: Dict[str, Any]) -> Dict[str, Any]:
    cls, have_gmpy2 = _load(job["repo_root"])
    curve, strategy = job["curve"], job["strategy"]
    bound, rep, seed = job["bound"], job["replicate"], job["seed"]
    rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name in SCHEMAS}

    # Warm the per-process, per-curve state that is not solver state (module
    # imports, python-ecdsa's fixed-base table) so that setup measures the
    # recovery structure only.
    warm_ns, _ = timed(lambda: cls(curve, 2, "bsgs").generate_keypair())

    temp_before, rss_before, hwm_before = temperature_c(), rss_kb(), hwm_kb()
    setup_ns, he = timed(lambda: cls(curve, bound, strategy))
    rss_after, hwm_after, temp_after = rss_kb(), hwm_kb(), temperature_c()
    state_bytes, state_entries = _state_size(he)
    rows["setup"].append({
        "mode": "build", "setup_ns": setup_ns, "warmup_ns": warm_ns,
        "rss_before_kb": rss_before, "rss_after_kb": rss_after,
        "hwm_before_kb": hwm_before, "hwm_after_kb": hwm_after,
        "state_bytes": state_bytes, "state_entries": state_entries,
        "cache_bytes": None, "temp_before_c": temp_before, "temp_after_c": temp_after,
    })

    priv, pub = he.generate_keypair()

    def decrypt_workload(name: str, messages: Sequence[int], repeats: int = 1) -> None:
        ciphertexts = [he.encrypt(pub, m) for m in messages]
        sample = 0
        for _ in range(repeats):
            for m, ct in zip(messages, ciphertexts):
                latency, got = timed(lambda ct=ct: he.decrypt(priv, ct))
                if got != m:
                    raise RuntimeError(f"decrypt returned {got}, expected {m}")
                rows["decrypt"].append({"workload": name, "sample": sample,
                                        "message": m, "latency_ns": latency})
                sample += 1

    n_uniform = job.get("decrypt_samples", 0)
    if n_uniform:
        base_seed = seed + 1000003 * rep + bound % 999983
        # One untimed decryption first: interpreter and allocator warm-up.
        he.decrypt(priv, he.encrypt(pub, 1))
        decrypt_workload("uniform", uniform_messages(bound, n_uniform, base_seed))
        if job.get("small_samples", 0):
            decrypt_workload("small", small_messages(bound, job["small_samples"], base_seed))
        if job.get("boundary_repeats", 0):
            decrypt_workload("boundary", [-bound, 0, bound], job["boundary_repeats"])

    iters = job.get("ops_iters", 0)
    if iters:
        op_seed = seed + 7000001 * rep
        messages = uniform_messages(bound, iters, op_seed)
        rng = random.Random(op_seed)
        a, b = min(137, max(1, bound // 10)), -min(59, max(1, bound // 20))
        ct_a, ct_b = he.encrypt(pub, a), he.encrypt(pub, b)
        big = [rng.getrandbits(32) | (1 << 31) for _ in range(iters)]

        if he.decrypt(priv, he.add(ct_a, ct_b)) != a + b:
            raise RuntimeError("addition is incorrect")
        if he.decrypt(priv, he.subtract(ct_a, ct_b)) != a - b:
            raise RuntimeError("subtraction is incorrect")
        if abs(3 * a) <= bound and he.decrypt(priv, he.scalar_multiply(ct_a, 3)) != 3 * a:
            raise RuntimeError("scalar multiplication is incorrect")
        if abs(a + 17) <= bound and he.decrypt(priv, he.add_constant(ct_a, 17)) != a + 17:
            raise RuntimeError("constant addition is incorrect")
        if he.decrypt(priv, he.re_randomize(pub, ct_a)) != a:
            raise RuntimeError("re-randomization is incorrect")

        operations = [
            ("keygen", lambda i: he.generate_keypair()),
            ("encrypt", lambda i: he.encrypt(pub, messages[i])),
            ("add", lambda i: he.add(ct_a, ct_b)),
            ("subtract", lambda i: he.subtract(ct_a, ct_b)),
            ("scalar_mul_3", lambda i: he.scalar_multiply(ct_a, 3)),
            ("scalar_mul_32bit", lambda i: he.scalar_multiply(ct_a, big[i])),
            ("add_constant", lambda i: he.add_constant(ct_a, 17)),
            ("re_randomize", lambda i: he.re_randomize(pub, ct_a)),
        ]
        from elgamal_he.serialization import (
            bytes_to_ciphertext, ciphertext_to_bytes, ciphertext_to_tagged_bytes,
            private_key_to_hex, public_key_to_hex,
        )
        wire = ciphertext_to_bytes(ct_a)
        if he.decrypt(priv, bytes_to_ciphertext(he, wire)) != a:
            raise RuntimeError("serialization round trip is incorrect")
        operations += [
            ("serialize", lambda i: ciphertext_to_bytes(ct_a)),
            ("deserialize", lambda i: bytes_to_ciphertext(he, wire)),
            ("validate_public_key", lambda i: he.validate_public_key(pub)),
        ]
        rows["sizes"].append({
            "compressed_bytes": len(wire),
            "uncompressed_bytes": len(ciphertext_to_bytes(ct_a, compressed=False)),
            "tagged_bytes": len(ciphertext_to_tagged_bytes(ct_a)),
            "public_key_bytes": len(public_key_to_hex(pub)) // 2,
            "private_key_bytes": len(private_key_to_hex(priv, he)) // 2,
        })
        for name, fn in operations:          # warm-up, untimed
            for i in range(min(3, iters)):
                fn(i)
        for i in range(iters):               # interleaved, so drift is shared
            for name, fn in operations:
                latency, _ = timed(lambda: fn(i))
                rows["ops"].append({"operation": name, "iteration": i,
                                    "latency_ns": latency})
    return {"gmpy2": have_gmpy2, "rows": rows}


def worker_cache(job: Dict[str, Any]) -> Dict[str, Any]:
    cls, have_gmpy2 = _load(job["repo_root"])
    curve, bound, mode = job["curve"], job["bound"], job["mode"]
    path = Path(job["cache_path"])
    if mode == "cache_build" and path.exists():
        path.unlink()
    if mode == "cache_load" and not path.exists():
        raise RuntimeError(f"cache file is missing: {path}")
    warm_ns, _ = timed(lambda: cls(curve, 2, "bsgs").generate_keypair())
    temp_before, rss_before, hwm_before = temperature_c(), rss_kb(), hwm_kb()
    setup_ns, he = timed(lambda: cls(curve, bound, "table", cache_path=str(path),
                                     cache_verify=job.get("verify", "sample")))
    rss_after, hwm_after, temp_after = rss_kb(), hwm_kb(), temperature_c()
    if he.loaded_from_cache != (mode == "cache_load"):
        raise RuntimeError(f"expected mode {mode}, loaded_from_cache={he.loaded_from_cache}")
    priv, pub = he.generate_keypair()
    for m in (-bound, -1, 0, 1, bound):
        if he.decrypt(priv, he.encrypt(pub, m)) != m:
            raise RuntimeError("cached solver decrypts incorrectly")
    state_bytes, state_entries = _state_size(he)
    return {"gmpy2": have_gmpy2, "rows": {"setup": [{
        "mode": mode if job.get("verify", "sample") == "sample" else f"{mode}_{job['verify']}",
        "setup_ns": setup_ns, "warmup_ns": warm_ns,
        "rss_before_kb": rss_before, "rss_after_kb": rss_after,
        "hwm_before_kb": hwm_before, "hwm_after_kb": hwm_after,
        "state_bytes": state_bytes, "state_entries": state_entries,
        "cache_bytes": path.stat().st_size,
        "temp_before_c": temp_before, "temp_after_c": temp_after,
    }]}}


class _SignedSearch:
    """Three ways to search [-N, N], with identical per-step arithmetic.

    Every variant spends one point addition and one key computation per giant
    step and counts its table probes, so the comparison isolates how the
    search is organized.  ``two_pass`` searches [0, N] and then the negated
    point; ``translated`` searches [0, 2N] once; ``negation_map`` is the
    library's organization (windows [-s, s], visited outwards from zero)
    without its batching.
    """

    def __init__(self, backend, bound: int, variant: str):
        self.backend, self.bound, self.variant = backend, bound, variant
        add, g = backend.add, backend.generator
        if variant == "negation_map":
            self.half = math.isqrt(bound)
            self.width = 2 * self.half + 1
            self.max_index = -(-(bound - self.half) // self.width) if bound > self.half else 0
            table = {backend.sym_coords(backend.identity)[0]: 0}
            point = backend.identity
            for j in range(1, self.half + 1):
                point = add(point, g)
                u, v = backend.sym_coords(point)
                table[u] = (j << 1) | (v & 1)
            self.stride = backend.base_mul(self.width)
            self.neg_stride = backend.neg(self.stride)
        else:
            span = bound if variant == "two_pass" else 2 * bound
            self.m = math.isqrt(span) + 1
            table = {}
            point = backend.identity
            for j in range(self.m):
                if j:
                    point = add(point, g)
                table.setdefault(backend.point_key(point), j)
            self.neg_stride = backend.neg(backend.base_mul(self.m))
            self.shift = backend.base_mul(bound)
            self.span = span
        self.table = table

    def _forward(self, point) -> Tuple[Optional[int], int]:
        backend, table = self.backend, self.table
        add, key = backend.add, backend.point_key
        gamma, probes = point, 0
        for i in range(self.m):
            probes += 1
            j = table.get(key(gamma))
            if j is not None and i * self.m + j <= self.span:
                return i * self.m + j, probes
            gamma = add(gamma, self.neg_stride)
        return None, probes

    def solve(self, point) -> Tuple[int, int]:
        backend = self.backend
        if self.variant == "two_pass":
            k, probes = self._forward(point)
            if k is not None:
                return k, probes
            k, more = self._forward(backend.neg(point))
            if k is None:
                raise RuntimeError("not found")
            return -k, probes + more
        if self.variant == "translated":
            k, probes = self._forward(backend.add(point, self.shift))
            if k is None:
                raise RuntimeError("not found")
            return k - self.bound, probes
        table, add, sym = self.table, backend.add, backend.sym_coords

        def test(gamma, i):
            u, v = sym(gamma)
            hit = table.get(u)
            if hit is None:
                return None
            j = hit >> 1
            return i * self.width + (j if (hit & 1) == (v & 1) else -j)

        probes = 1
        k = test(point, 0)
        if k is not None:
            return k, probes
        forward = backward = point
        for i in range(1, self.max_index + 1):
            forward = add(forward, self.neg_stride)
            probes += 1
            k = test(forward, i)
            if k is not None:
                return k, probes
            backward = add(backward, self.stride)
            probes += 1
            k = test(backward, -i)
            if k is not None:
                return k, probes
        raise RuntimeError("not found")


def worker_signed_bsgs(job: Dict[str, Any]) -> Dict[str, Any]:
    _cls, have_gmpy2 = _load(job["repo_root"])
    from elgamal_he.backends import get_backend
    from elgamal_he.discrete_log import BSGSSolver

    backend = get_backend(job["curve"])
    bound, rep = job["bound"], job["replicate"]
    messages = uniform_messages(bound, job["samples"], job["seed"] + 31 * rep + bound % 999983)
    points = [backend.base_mul(m) for m in messages]
    rows = []
    for variant in ("two_pass", "translated", "negation_map", "library"):
        if variant == "library":
            solver = BSGSSolver(backend, bound)
            entries = solver.stats()["baby_steps"]
            solve = lambda p: (solver.solve_signed(p), None)  # noqa: E731
        else:
            search = _SignedSearch(backend, bound, variant)
            entries = len(search.table)
            solve = search.solve
        solve(points[0])                                       # warm-up
        for index, (m, point) in enumerate(zip(messages, points)):
            latency, (got, probes) = timed(lambda: solve(point))
            if got != m:
                raise RuntimeError(f"{variant} returned {got}, expected {m}")
            rows.append({"variant": variant, "table_entries": entries, "sample": index,
                         "message": m, "probes": probes, "latency_ns": latency})
    return {"gmpy2": have_gmpy2, "rows": {"signed_bsgs": rows}}


def worker_tables(job: Dict[str, Any]) -> Dict[str, Any]:
    """Build one table representation and time recovery from it.

    All three representations are filled through the same batched arithmetic,
    so build time, memory and lookup latency differ only through how the
    table is stored and queried.  Recovery is timed on the bare point m*G
    (no ElGamal unmasking), one representation per process.
    """
    _cls, have_gmpy2 = _load(job["repo_root"])
    from alternatives import KeyDictTable, PointDictTable
    from elgamal_he.backends import get_backend
    from elgamal_he.discrete_log import TableLookupSolver

    backend = get_backend(job["curve"])
    bound, rep, variant = job["bound"], job["replicate"], job["variant"]
    builders = {
        "packed": lambda: TableLookupSolver(backend, bound),
        "dict_keys": lambda: KeyDictTable(backend, bound),
        "dict_points": lambda: PointDictTable(backend, bound),
    }
    # Targets first, so that their memory is not attributed to the table.
    messages = uniform_messages(bound, job["lookups"], job["seed"] + 53 * rep + bound % 999983)
    points = [backend.base_mul(m) for m in messages]
    rss_before, hwm_before = rss_kb(), hwm_kb()
    build_ns, table = timed(builders[variant])
    rss_after, hwm_after = rss_kb(), hwm_kb()
    entries = bound if variant == "packed" else table.entries
    table.solve_signed(points[0])                              # warm-up
    rows = []
    for index, (m, point) in enumerate(zip(messages, points)):
        latency, got = timed(lambda: table.solve_signed(point))
        if got != m:
            raise RuntimeError(f"{variant} returned {got}, expected {m}")
        rows.append({"variant": variant, "entries": entries, "build_ns": build_ns,
                     "rss_before_kb": rss_before, "rss_after_kb": rss_after,
                     "hwm_before_kb": hwm_before, "hwm_after_kb": hwm_after,
                     "sample": index, "message": m, "latency_ns": latency})
    return {"gmpy2": have_gmpy2, "rows": {"tables": rows}}


def worker_primitives(job: Dict[str, Any]) -> Dict[str, Any]:
    _cls, have_gmpy2 = _load(job["repo_root"])
    import secrets

    curve, iters, impl = job["curve"], job["iters"], job["impl"]
    rows: List[Dict[str, Any]] = []

    def record(name: str, fn, count: int, per: int = 1) -> None:
        fn()
        for i in range(count):
            latency, _ = timed(fn)
            rows.append({"primitive": name, "iteration": i, "latency_ns": latency // per})

    if impl == "library":
        from elgamal_he.backends import get_backend
        from elgamal_he.backends.base import Stepper

        backend = get_backend(curve)
        n = backend.order
        scalars = [secrets.randbelow(n - 1) + 1 for _ in range(8)]
        p1, p2 = backend.base_mul(scalars[0]), backend.base_mul(scalars[1])
        counter = iter(range(10 ** 9))
        record("fixed_base_mul", lambda: backend.base_mul(scalars[next(counter) % 8]), iters)
        record("variable_base_mul", lambda: backend.scalar_mul(scalars[next(counter) % 8], p1), iters)
        record("small_base_mul", lambda: backend.base_mul(54321), iters)
        record("point_add", lambda: backend.add(p1, p2), iters * 4)
        record("point_add_and_key", lambda: backend.sym_coords(backend.add(p1, p2)), iters * 4)
        block = 128
        fast = backend.stepper(backend.generator, block)
        slow = Stepper(backend, backend.generator, block)
        record("stepper_keys_per_point", lambda: fast.sym_keys(p1), iters, 2 * block)
        record("stepper_coords_per_point", lambda: fast.sym_coords(p1), iters, 2 * block)
        record("sequential_coords_per_point", lambda: slow.sym_coords(p1), max(3, iters // 5), 2 * block)
        wire = backend.encode_point(p1)
        record("encode_point", lambda: backend.encode_point(p1), iters)
        record("decode_point_validated", lambda: backend.decode_point(wire), iters)
    else:
        from alternatives import operators_for

        group = operators_for(curve)
        n = group.order
        scalars = [secrets.randbelow(n - 1) + 1 for _ in range(8)]
        p1, p2 = group.mul(scalars[0], group.generator), group.mul(scalars[1], group.generator)
        counter = iter(range(10 ** 9))
        record("fixed_base_mul", lambda: group.mul(scalars[next(counter) % 8], group.generator), iters)
        record("variable_base_mul", lambda: group.mul(scalars[next(counter) % 8], p1), iters)
        record("small_base_mul", lambda: group.mul(54321, group.generator), iters)
        record("point_add", lambda: group.add(p1, p2), iters * 4)
        record("point_add_and_key", lambda: group.key(group.add(p1, p2)), iters * 4)
    return {"gmpy2": have_gmpy2, "rows": {"primitives": rows}}


WORKERS = {"run": worker_run, "cache": worker_cache,
           "signed_bsgs": worker_signed_bsgs, "tables": worker_tables,
           "primitives": worker_primitives}


# --------------------------------------------------------------------------- #
# Coordinator
# --------------------------------------------------------------------------- #

def _append(path: Path, fields: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def run_jobs(out_dir: Path, campaign: str, jobs: List[Dict[str, Any]],
             args: argparse.Namespace) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(args.repo_root).resolve()
    meta_path = out_dir / f"environment_{campaign}.json"
    meta = {"campaign": campaign, "arguments": {k: v for k, v in vars(args).items() if k != "func"},
            "start": environment(repo_root)}
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))
    governors = meta["start"]["cpu_governors"]
    if governors and governors != ["performance"]:
        print(f"note: CPU governor is {governors}; recorded, not changed", file=sys.stderr)

    failures = 0
    for index, job in enumerate(jobs, 1):
        job = dict(job, repo_root=str(repo_root), seed=args.seed)
        label = " ".join(f"{k}={job[k]}" for k in ("impl", "curve", "strategy", "variant",
                                                    "bound", "replicate", "mode") if k in job)
        print(f"[{campaign} {index}/{len(jobs)}] {label}", flush=True)
        state = machine_state()
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        t0 = time.time()
        cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", json.dumps(job)]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=args.worker_timeout)
            code, out, err = done.returncode, done.stdout, done.stderr
        except subprocess.TimeoutExpired:
            code, out, err = 124, "", f"timeout after {args.worker_timeout}s"
        elapsed = time.time() - t0
        payload = None
        if code == 0:
            try:
                payload = json.loads(out)
            except ValueError:
                code, err = 2, f"worker printed invalid JSON: {out[-500:]!r}"
        _append(out_dir / "jobs.csv", JOB_FIELDS, [dict(
            state, campaign=campaign, index=index, started=started,
            elapsed_s=f"{elapsed:.3f}", returncode=code,
            job=json.dumps({k: v for k, v in job.items() if k != "repo_root"}, sort_keys=True))])
        if payload is None:
            failures += 1
            print(f"  FAILED ({code}): {err.strip()[-800:]}", file=sys.stderr, flush=True)
            _append(out_dir / "errors.csv", ERROR_FIELDS, [{
                "campaign": campaign, "returncode": code,
                "job": json.dumps(job, sort_keys=True), "error": err.strip()[-4000:]}])
        else:
            common = {
                "campaign": campaign, "impl": job.get("impl", "library"),
                "gmpy2": int(bool(payload["gmpy2"])), "curve": job["curve"],
                "strategy": job.get("strategy", ""), "bound": job.get("bound", ""),
                "replicate": job.get("replicate", 0),
            }
            for name, rows in payload["rows"].items():
                _append(out_dir / f"{name}.csv", COMMON + SCHEMAS[name],
                        (dict(common, **row) for row in rows))
        if args.cooldown > 0:
            time.sleep(args.cooldown)

    meta["end"] = environment(repo_root)
    meta["failures"] = failures
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))
    print(f"{campaign}: {len(jobs) - failures}/{len(jobs)} jobs succeeded -> {out_dir}")
    return 1 if failures else 0


def _interleave(reps: int, configs: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    jobs = []
    for rep in range(reps):
        order = list(configs)
        random.Random(seed * 1009 + rep).shuffle(order)
        jobs.extend(dict(config, replicate=rep) for config in order)
    return jobs


def cmd_run(args: argparse.Namespace) -> int:
    configs = [
        {"kind": "run", "curve": curve, "strategy": strategy,
         "bound": bound, "ops_iters": args.ops_iters,
         "decrypt_samples": args.decrypt_samples, "small_samples": args.small_samples,
         "boundary_repeats": args.boundary_repeats}
        for curve in args.curves for strategy in args.strategies for bound in args.bounds
    ]
    return run_jobs(Path(args.out), args.campaign, _interleave(args.reps, configs, args.seed), args)


def cmd_cache(args: argparse.Namespace) -> int:
    out = Path(args.out)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out / "cache_files"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs: List[Dict[str, Any]] = []
    for rep in range(args.reps):
        for curve in args.curves:
            for bound in args.bounds:
                base = {"kind": "cache", "curve": curve,
                        "strategy": "table", "bound": bound, "replicate": rep,
                        "cache_path": str(cache_dir / f"{curve}_{bound}.cache")}
                jobs.append(dict(base, mode="cache_build"))
                jobs.append(dict(base, mode="cache_load"))
                if args.full_verify:
                    jobs.append(dict(base, mode="cache_load", verify="full"))
    code = run_jobs(out, args.campaign, jobs, args)
    if not args.keep_files:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return code


def cmd_signed(args: argparse.Namespace) -> int:
    configs = [{"kind": "signed_bsgs", "curve": curve,
                "strategy": "bsgs", "bound": bound, "samples": args.samples}
               for curve in args.curves for bound in args.bounds]
    return run_jobs(Path(args.out), args.campaign, _interleave(args.reps, configs, args.seed), args)


def cmd_tables(args: argparse.Namespace) -> int:
    configs = [{"kind": "tables", "curve": curve, "strategy": "table", "bound": bound,
                "variant": variant, "lookups": args.lookups}
               for curve in args.curves for bound in args.bounds for variant in args.variants]
    return run_jobs(Path(args.out), args.campaign, _interleave(args.reps, configs, args.seed), args)


def cmd_primitives(args: argparse.Namespace) -> int:
    configs = [{"kind": "primitives", "impl": impl, "curve": curve, "iters": args.iters}
               for curve in args.curves for impl in args.impls]
    return run_jobs(Path(args.out), args.campaign, _interleave(args.reps, configs, args.seed), args)


def cmd_info(args: argparse.Namespace) -> int:
    print(json.dumps(environment(Path(args.repo_root).resolve()), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, campaign: str) -> None:
        p.add_argument("--repo-root", default=str(REPO_ROOT))
        p.add_argument("--out", default="results/run")
        p.add_argument("--campaign", default=campaign)
        p.add_argument("--curves", nargs="+", default=["secp256r1"])
        p.add_argument("--reps", type=int, default=7,
                       help="fresh-process replicates per configuration")
        p.add_argument("--seed", type=int, default=20261224)
        p.add_argument("--cooldown", type=float, default=1.0,
                       help="seconds to idle between worker processes")
        p.add_argument("--worker-timeout", type=int, default=3600)

    p = sub.add_parser("run", help="setup, operation and decryption latency")
    common(p, "run")
    p.add_argument("--strategies", nargs="+", choices=["table", "bsgs"], default=["table", "bsgs"])
    p.add_argument("--bounds", nargs="+", type=int, default=[100000])
    p.add_argument("--ops-iters", type=int, default=25)
    p.add_argument("--decrypt-samples", type=int, default=31)
    p.add_argument("--small-samples", type=int, default=9)
    p.add_argument("--boundary-repeats", type=int, default=3)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("cache", help="table cache build/load")
    common(p, "cache")
    p.add_argument("--bounds", nargs="+", type=int, default=[100000])
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--full-verify", action="store_true")
    p.add_argument("--keep-files", action="store_true")
    p.set_defaults(func=cmd_cache)

    p = sub.add_parser("signed-bsgs", help="signed-interval search organizations")
    common(p, "signed_bsgs")
    p.add_argument("--bounds", nargs="+", type=int, default=[1000000])
    p.add_argument("--samples", type=int, default=30)
    p.set_defaults(func=cmd_signed)

    p = sub.add_parser("tables", help="lookup-table representations")
    common(p, "tables")
    p.add_argument("--bounds", nargs="+", type=int, default=[100000])
    p.add_argument("--variants", nargs="+", choices=["packed", "dict_keys", "dict_points"],
                   default=["packed", "dict_keys", "dict_points"])
    p.add_argument("--lookups", type=int, default=200)
    p.set_defaults(func=cmd_tables)

    p = sub.add_parser("primitives", help="group primitives")
    common(p, "primitives")
    p.add_argument("--impls", nargs="+", choices=["library", "operators"],
                   default=["library", "operators"],
                   help="the library's arithmetic, and the direct point operators "
                        "of tinyec / python-ecdsa")
    p.add_argument("--iters", type=int, default=30)
    p.set_defaults(func=cmd_primitives)

    p = sub.add_parser("info", help="print the environment description")
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.set_defaults(func=cmd_info)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_worker":
        job = json.loads(argv[1])
        payload = WORKERS[job["kind"]](job)
        sys.stdout.write(json.dumps(payload, separators=(",", ":")))
        return 0
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
