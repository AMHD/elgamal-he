#!/usr/bin/env python3
"""Numbers, tables and figures of the paper, from the measurement summary.

    python analysis/summarize.py results/pi --out results/summary     # raw -> summary
    python analysis/analyze.py results/summary --out results/summary  # summary -> everything else

The input is the folder written by ``summarize.py`` (``summary.csv``,
``magnitude.csv``, ``environment.json``).  Every value is the median across
fresh processes of a per-process statistic; ranges are minimum to maximum
across processes (see ``summarize.py``).

Outputs (under ``--out``)
-------------------------
``paper_values.tex``   every number quoted in the paper's prose, as a macro
``tables/*.tex``       table bodies
``figures/*.pdf``      figures
``performance.md``     the performance section of the README

Needs pandas and matplotlib (``pip install -r analysis/requirements.txt``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

CURVES = ["secp256r1", "secp384r1", "secp521r1", "Ed25519", "Ed448"]
LABEL = {"secp256r1": "P-256", "secp384r1": "P-384", "secp521r1": "P-521",
         "Ed25519": "Ed25519", "Ed448": "Ed448"}
TWO = ["secp256r1", "Ed25519"]
BOUND = 100_000            # plaintext bound of the cross-curve measurements
#: Configurations whose "uniform" workload is too small for a meaningful median.
#: The campaign decrypts 15 uniformly drawn plaintexts per process at the largest
#: baby-step giant-step bound (31 elsewhere), in three processes; with latency
#: proportional to |m|, the median of so few draws mostly reflects which
#: magnitudes happened to be drawn.  The best and worst case are reported instead.
SPARSE_UNIFORM = {("bsgs", 10**12)}
OPERATIONS = [
    ("keygen", "Key generation"),
    ("encrypt", "Encryption"),
    ("re_randomize", "Re-randomization"),
    ("scalar_mul_32bit", "Scalar mult.\\ (32-bit $k$)"),
    ("scalar_mul_3", "Scalar mult.\\ ($k=3$)"),
    ("add", "Ciphertext addition"),
    ("subtract", "Ciphertext subtraction"),
    ("add_constant", "Constant addition"),
    ("serialize", "Serialization"),
    ("deserialize", "Deserialization and validation"),
    ("validate_public_key", "Public-key validation"),
]

# Colour-blind-safe (Okabe-Ito); every series also has its own marker or dash.
C_TABLE, C_BSGS, C_GREY = "#0072B2", "#D55E00", "#6B6B6B"


# --------------------------------------------------------------------------- #
# Summary access
# --------------------------------------------------------------------------- #

class Data:
    """Keyed access to ``summary.csv``."""

    def __init__(self, folder: Path):
        frame = pd.read_csv(folder / "summary.csv", keep_default_na=False)
        self.frame = frame
        self.rows: Dict[tuple, pd.Series] = {}
        for _, row in frame.iterrows():
            bound = int(row["bound"]) if str(row["bound"]) != "" else None
            self.rows[(row["group"], row["curve"], row["arith"], row["strategy"],
                       bound, row["item"])] = row
        magnitude = folder / "magnitude.csv"
        self.magnitude = pd.read_csv(magnitude) if magnitude.exists() else pd.DataFrame()
        environment = folder / "environment.json"
        self.environment = json.loads(environment.read_text()) if environment.exists() else {}

    def row(self, group, curve, item, arith="fast", strategy="", bound=None):
        return self.rows.get((group, curve, arith, strategy, bound, item))

    def get(self, group, curve, item, arith="fast", strategy="", bound=None,
            stat="median") -> float:
        row = self.row(group, curve, item, arith, strategy, bound)
        return float("nan") if row is None else float(row[stat])

    def bounds(self, group, curve, item, arith="fast", strategy="") -> List[int]:
        return sorted(key[4] for key in self.rows
                      if key[0] == group and key[1] == curve and key[2] == arith
                      and key[3] == strategy and key[5] == item and key[4] is not None)

    # Shorthands for the quantities used most.
    def op(self, curve, operation, arith="fast", strategy="table", stat="median"):
        return self.get("ops", curve, operation, arith, strategy, BOUND, stat)

    def dec(self, curve, strategy, workload="uniform", arith="fast", bound=BOUND, stat="median"):
        if workload.startswith("uniform") and (strategy, bound) in SPARSE_UNIFORM:
            return float("nan")
        return self.get("decrypt", curve, workload, arith, strategy, bound, stat)

    def setup(self, curve, strategy, measure="setup_ms", arith="fast", bound=BOUND, stat="median"):
        return self.get("setup", curve, measure, arith, strategy, bound, stat)

    def cache(self, curve, mode, measure, bound, stat="median"):
        return self.get("cache", curve, f"{mode}.{measure}", "fast", "table", bound, stat)

    def prim(self, curve, name, arith="fast", stat="median"):
        return self.get("prim", curve, name, arith, "", None, stat)

    def signed(self, curve, bound, variant, measure, stat="median"):
        return self.get("signed", curve, f"{variant}.{measure}", "fast", "", bound, stat)

    def table(self, curve, bound, variant, measure, stat="median"):
        return self.get("tables", curve, f"{variant}.{measure}", "fast", "", bound, stat)


# --------------------------------------------------------------------------- #
# Number formatting
# --------------------------------------------------------------------------- #

def missing(value) -> bool:
    return value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value)))


def sig(value: float, digits: int = 3) -> str:
    """Fixed notation with ``digits`` significant figures and LaTeX thousands separators."""
    if missing(value):
        return "--"
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    decimals = max(0, digits - 1 - exponent)
    rounded = round(value, decimals)
    if rounded != 0 and math.floor(math.log10(abs(rounded))) != exponent:
        decimals = max(0, decimals - 1)          # 9.996 -> 10.0, not 10.00
    return f"{rounded:,.{decimals}f}".replace(",", "{,}")


def whole(value) -> str:
    return "--" if missing(value) else f"{float(value):,.0f}".replace(",", "{,}")


def factor(value: float) -> str:
    """A ratio: one decimal below 10, none above."""
    if missing(value):
        return "--"
    return f"{value:.1f}" if value < 9.95 else whole(value)


def power(bound: float) -> str:
    return f"$10^{{{round(math.log10(bound))}}}$"


def exponent(bound: float) -> int:
    return round(math.log10(bound))


class Values:
    """The numbers quoted in the paper's prose, as ``\\val{key}`` macros."""

    def __init__(self) -> None:
        self.items: Dict[str, str] = {}

    def put(self, key: str, text: str) -> None:
        if key in self.items and self.items[key] != text:
            raise ValueError(f"value {key} defined twice")
        self.items[key] = text

    def write(self, path: Path) -> None:
        lines = ["% Generated by analysis/analyze.py -- do not edit by hand.",
                 "% Every measured number in the prose is \\val{<key>}."]
        for key in sorted(self.items):
            lines.append(f"\\expandafter\\def\\csname pv@{key}\\endcsname{{{self.items[key]}}}")
        path.write_text("\n".join(lines) + "\n")


def breakeven(setup_t: float, setup_b: float, dec_t: float, dec_b: float) -> float:
    """Decryptions after which a table's total cost drops below BSGS's."""
    if missing(setup_t) or missing(setup_b) or missing(dec_t) or missing(dec_b):
        return float("nan")
    if dec_b <= dec_t:
        return float("inf")
    return max(0.0, (setup_t - setup_b) / (dec_b - dec_t))


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #

def collect_values(d: Data) -> Values:
    v = Values()
    for curve in CURVES:
        for arith in ("fast", "pure"):
            for key, _ in OPERATIONS:
                v.put(f"op.{key}.{curve}.{arith}", sig(d.op(curve, key, arith)))
            v.put(f"op.add_constant_bsgs.{curve}.{arith}",
                  sig(d.op(curve, "add_constant", arith, "bsgs")))
            for key in ("add", "subtract", "add_constant", "serialize", "scalar_mul_3",
                        "validate_public_key"):
                v.put(f"op_us.{key}.{curve}.{arith}", sig(1000 * d.op(curve, key, arith)))
            for strategy in ("table", "bsgs"):
                for workload in ("uniform", "small", "edge", "zero", "uniform_mean"):
                    v.put(f"dec.{strategy}.{workload}.{curve}.{arith}",
                          sig(d.dec(curve, strategy, workload, arith)))
                v.put(f"setup.{strategy}.{curve}.{arith}", sig(d.setup(curve, strategy, arith=arith)))
                v.put(f"mem.{strategy}.{curve}.{arith}",
                      sig(d.setup(curve, strategy, "rss_mib", arith)))
        # How much slower everything is without gmpy2.
        gains = {
            "encrypt": d.op(curve, "encrypt", "pure") / d.op(curve, "encrypt"),
            "keygen": d.op(curve, "keygen", "pure") / d.op(curve, "keygen"),
            "add": d.op(curve, "add", "pure") / d.op(curve, "add"),
            "dec_table": d.dec(curve, "table", arith="pure") / d.dec(curve, "table"),
            "dec_bsgs": d.dec(curve, "bsgs", arith="pure") / d.dec(curve, "bsgs"),
            "setup_table": d.setup(curve, "table", arith="pure") / d.setup(curve, "table"),
            "setup_bsgs": d.setup(curve, "bsgs", arith="pure") / d.setup(curve, "bsgs"),
        }
        for name, value in gains.items():
            v.put(f"gain.{name}.{curve}", factor(value))
        # Recovery overhead: decryption minus the scalar multiplication it contains.
        mul_ms = d.prim(curve, "lib.variable_base_mul") / 1000
        v.put(f"dec.table.overhead_us.{curve}",
              sig((d.dec(curve, "table") - mul_ms) * 1000, 2))
        v.put(f"prim.varmul_ms.{curve}", sig(mul_ms))
        for arith in ("fast", "pure"):
            for name in ("fixed_base_mul", "variable_base_mul", "point_add",
                         "stepper_keys_per_point", "stepper_coords_per_point",
                         "sequential_coords_per_point", "decode_point_validated"):
                v.put(f"prim.lib.{name}.{curve}.{arith}", sig(d.prim(curve, f"lib.{name}", arith)))
            for name in ("fixed_base_mul", "variable_base_mul", "point_add"):
                v.put(f"prim.op.{name}.{curve}.{arith}", sig(d.prim(curve, f"op.{name}", arith)))
        v.put(f"prim.batch_gain.{curve}",
              factor(d.prim(curve, "lib.sequential_coords_per_point")
                     / d.prim(curve, "lib.stepper_coords_per_point")))
        v.put(f"prim.batch_gain_pure.{curve}",
              factor(d.prim(curve, "lib.sequential_coords_per_point", "pure")
                     / d.prim(curve, "lib.stepper_coords_per_point", "pure")))
        v.put(f"prim.mul_gain.{curve}",
              factor(d.prim(curve, "op.variable_base_mul") / d.prim(curve, "lib.variable_base_mul")))
        v.put(f"prim.add_gain.{curve}",
              factor(d.prim(curve, "op.point_add") / d.prim(curve, "lib.point_add")))
        v.put(f"prim.op_mul_ms.{curve}", sig(d.prim(curve, "op.variable_base_mul") / 1000))
        v.put(f"prim.fixmul_ms.{curve}", sig(d.prim(curve, "lib.fixed_base_mul") / 1000))
        v.put(f"size.ct.{curve}", whole(d.get("size", curve, "compressed_bytes", arith="")))
        v.put(f"size.ctu.{curve}", whole(d.get("size", curve, "uncompressed_bytes", arith="")))
        v.put(f"size.pk.{curve}", whole(d.get("size", curve, "public_key_bytes", arith="")))

    def spread(name: str, values: Sequence[float]) -> None:
        values = [x for x in values if not missing(x)]
        if values:
            fmt = sig if name.startswith(("setup.", "mem.")) else factor
            v.put(f"{name}.min", fmt(min(values)))
            v.put(f"{name}.max", fmt(max(values)))

    for name in ("encrypt", "dec_table", "setup_table", "setup_bsgs", "add"):
        source = {"encrypt": lambda c, a: d.op(c, "encrypt", a),
                  "dec_table": lambda c, a: d.dec(c, "table", arith=a),
                  "setup_table": lambda c, a: d.setup(c, "table", arith=a),
                  "setup_bsgs": lambda c, a: d.setup(c, "bsgs", arith=a),
                  "add": lambda c, a: d.op(c, "add", a)}[name]
        spread(f"gain.{name}", [source(c, "pure") / source(c, "fast") for c in CURVES])
        spread(f"gain.{name}.weierstrass",
               [source(c, "pure") / source(c, "fast") for c in CURVES[:3]])
        spread(f"gain.{name}.edwards",
               [source(c, "pure") / source(c, "fast") for c in CURVES[3:]])
    # Operations that gmpy2 makes slower, as a percentage of the pure-Python latency.
    slower = [100 * (d.op(c, "serialize", "fast") / d.op(c, "serialize", "pure") - 1) for c in CURVES]
    slower = [x for x in slower if not missing(x)]
    if slower:
        v.put("gmpy.serialize_slower.min", whole(min(slower)))
        v.put("gmpy.serialize_slower.max", whole(max(slower)))
    spread("prim.batch_gain", [d.prim(c, "lib.sequential_coords_per_point")
                               / d.prim(c, "lib.stepper_coords_per_point") for c in CURVES])
    spread("prim.batch_gain_pure", [d.prim(c, "lib.sequential_coords_per_point", "pure")
                                    / d.prim(c, "lib.stepper_coords_per_point", "pure")
                                    for c in CURVES])
    spread("prim.mul_gain.weierstrass",
           [d.prim(c, "op.variable_base_mul") / d.prim(c, "lib.variable_base_mul")
            for c in CURVES[:3]])
    spread("prim.mul_gain.edwards",
           [d.prim(c, "op.variable_base_mul") / d.prim(c, "lib.variable_base_mul")
            for c in CURVES[3:]])
    spread("setup.table", [d.setup(c, "table") for c in CURVES])
    spread("mem.table", [d.setup(c, "table", "rss_mib") for c in CURVES])
    spread("setup.bsgs", [d.setup(c, "bsgs") for c in CURVES])

    for curve in TWO:
        short = LABEL[curve].replace("-", "")
        table_bounds = d.bounds("setup", curve, "setup_ms", strategy="table")
        bsgs_bounds = d.bounds("setup", curve, "setup_ms", strategy="bsgs")
        for bound in sorted(set(table_bounds) | set(bsgs_bounds)):
            key = f"sc.{short}.N{exponent(bound)}"
            st, sb = d.setup(curve, "table", bound=bound), d.setup(curve, "bsgs", bound=bound)
            dt, db = d.dec(curve, "table", bound=bound), d.dec(curve, "bsgs", bound=bound)
            v.put(f"{key}.tsetup", sig(st))
            v.put(f"{key}.tsetup_s", sig(st / 1000))
            v.put(f"{key}.tstate", sig(d.setup(curve, "table", "state_mib", bound=bound)))
            v.put(f"{key}.trss", sig(d.setup(curve, "table", "rss_mib", bound=bound)))
            v.put(f"{key}.tdec", sig(dt))
            v.put(f"{key}.bsetup", sig(sb))
            v.put(f"{key}.bsetup_s", sig(sb / 1000))
            v.put(f"{key}.brss", sig(d.setup(curve, "bsgs", "rss_mib", bound=bound)))
            v.put(f"{key}.bdec", sig(db))
            v.put(f"{key}.bmean", sig(d.dec(curve, "bsgs", "uniform_mean", bound=bound)))
            v.put(f"{key}.bedge", sig(d.dec(curve, "bsgs", "edge", bound=bound)))
            v.put(f"{key}.bsmall", sig(d.dec(curve, "bsgs", "small", bound=bound)))
            v.put(f"{key}.load", sig(d.cache(curve, "cache_load", "setup_ms", bound)))
            v.put(f"{key}.load_rss", sig(d.cache(curve, "cache_load", "rss_mib", bound)))
            v.put(f"{key}.file", sig(d.cache(curve, "cache_load", "file_mib", bound)))
            load = d.cache(curve, "cache_load", "setup_ms", bound)
            v.put(f"{key}.load_s", sig(load / 1000))
            v.put(f"{key}.load_gain", factor(st / load) if not missing(load) else "--")
            q = breakeven(st, sb, dt, db)
            v.put(f"{key}.breakeven", "--" if missing(q) else whole(math.ceil(q)))
            q = breakeven(load, sb, dt, db)
            v.put(f"{key}.breakeven_cached", "--" if missing(q) else whole(math.ceil(q)))
            v.put(f"{key}.bdec_s", sig(db / 1000))
            edge, small = (d.dec(curve, "bsgs", w, bound=bound) for w in ("edge", "small"))
            v.put(f"{key}.bedge_s", sig(edge / 1000))
            # Latency is linear in |m|, so uniform plaintexts cost the midpoint on average.
            v.put(f"{key}.bmid_s", sig((edge + small) / 2000, 2))
            v.put(f"{key}.bsgs_over_table", factor(100 * (db / dt - 1)))
            v.put(f"{key}.edge_over_uniform",
                  factor(d.dec(curve, "bsgs", "edge", bound=bound) / db))
            v.put(f"{key}.us_per_entry", sig(st * 1000 / bound))
            v.put(f"{key}.edge_ratio", factor(d.dec(curve, "bsgs", "edge", bound=bound)
                                              / d.dec(curve, "bsgs", "small", bound=bound)))
        for bound in d.bounds("signed", curve, "two_pass.ms"):
            for variant in ("two_pass", "translated", "negation_map", "library"):
                key = f"signed.{short}.N{exponent(bound)}.{variant}"
                v.put(f"{key}.ms", sig(d.signed(curve, bound, variant, "ms")))
                v.put(f"{key}.probes", whole(d.signed(curve, bound, variant, "probes_mean")))
                v.put(f"{key}.probes_max", whole(d.signed(curve, bound, variant, "probes_max", "max")))
                v.put(f"{key}.entries", whole(d.signed(curve, bound, variant, "entries")))
            key = f"signed.{short}.N{exponent(bound)}"
            ours = d.signed(curve, bound, "negation_map", "ms")
            v.put(f"{key}.vs_two_pass", factor(d.signed(curve, bound, "two_pass", "ms") / ours))
            v.put(f"{key}.vs_translated", factor(d.signed(curve, bound, "translated", "ms") / ours))
            v.put(f"{key}.batch_gain", factor(ours / d.signed(curve, bound, "library", "ms")))
        for bound in d.bounds("tables", curve, "packed.rss_mib"):
            for variant in ("packed", "dict_keys", "dict_points"):
                key = f"tab.{short}.N{exponent(bound)}.{variant}"
                rss = d.table(curve, bound, variant, "rss_mib")
                v.put(f"{key}.build", sig(d.table(curve, bound, variant, "build_ms")))
                v.put(f"{key}.rss", sig(rss))
                v.put(f"{key}.bytes", whole(rss * 2**20 / bound))
                v.put(f"{key}.lookup", sig(d.table(curve, bound, variant, "lookup_us")))
                v.put(f"{key}.entries", whole(d.table(curve, bound, variant, "entries")))
            key = f"tab.{short}.N{exponent(bound)}"
            packed = d.table(curve, bound, "packed", "rss_mib")
            v.put(f"{key}.mem_gain_points", factor(d.table(curve, bound, "dict_points", "rss_mib") / packed))
            v.put(f"{key}.mem_gain_keys", factor(d.table(curve, bound, "dict_keys", "rss_mib") / packed))
            extra = (d.table(curve, bound, "packed", "lookup_us")
                     - d.table(curve, bound, "dict_keys", "lookup_us"))
            v.put(f"{key}.lookup_cost_us", sig(extra, 2))
            v.put(f"{key}.lookup_share", factor(100 * extra / (1000 * d.dec(curve, "table"))))
            v.put(f"{key}.build_ratio", f"{d.table(curve, bound, 'packed', 'build_ms') / d.table(curve, bound, 'dict_points', 'build_ms'):.2f}")
            v.put(f"{key}.points_over_keys",
                  factor(d.table(curve, bound, "dict_points", "rss_mib")
                         / d.table(curve, bound, "dict_keys", "rss_mib")))
            v.put(f"{key}.keys_over_packed",
                  factor(d.table(curve, bound, "dict_keys", "rss_mib") / packed))
        largest = max(d.bounds("tables", curve, "packed.rss_mib"), default=None)
        if largest:
            density = d.table(curve, largest, "dict_points", "rss_mib") * 2**20 / largest
            v.put(f"tab.{short}.N7.dict_points_gib", sig(density * 10**7 / 2**30, 2))

    if not d.magnitude.empty:
        frame = d.magnitude
        bound = frame["message"].abs().max()
        x, y = frame["message"].abs() / bound, frame["ms"]
        slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
        intercept = y.mean() - slope * x.mean()
        residual = ((y - (intercept + slope * x)) ** 2).sum()
        total = ((y - y.mean()) ** 2).sum()
        v.put("mag.r2", f"{1 - residual / total:.3f}")
        v.put("mag.intercept", sig(intercept))
        v.put("mag.slope", sig(slope))
        v.put("mag.points", whole(len(frame)))
        positive, negative = frame[frame["message"] > 0], frame[frame["message"] < 0]
        v.put("mag.sign_ratio", f"{negative['ms'].median() / positive['ms'].median():.2f}")

    env = d.environment
    monitor = env.get("monitor") or {}
    if monitor:
        v.put("env.temp_min", sig(monitor["temp_c_min"]))
        v.put("env.temp_max", sig(monitor["temp_c_max"]))
    if env.get("jobs") is not None:
        v.put("env.jobs", whole(env["jobs"]))
        v.put("env.jobs_failed", whole(env["jobs_failed"]))
        v.put("env.hours", f"{env['job_seconds_total'] / 3600:.1f}")
    for key in ("kernel", "python"):
        if env.get(key):
            v.put(f"env.{key}", str(env[key]))
    return v


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def table_operations(d: Data) -> str:
    """Operation latency and recovery state per curve (gmpy2 arithmetic).

    Three blocks: milliseconds, microseconds, and the recovery state.
    """
    lines = []

    def line(label: str, values: Sequence[float], scale: float = 1.0) -> None:
        lines.append(f"{label} & " + " & ".join(sig(x * scale) for x in values) + r" \\")

    def op(key: str):
        return [d.op(c, key) for c in CURVES]

    line("Key generation", op("keygen"))
    line("Encryption", op("encrypt"))
    line("Decryption, table", [d.dec(c, "table") for c in CURVES])
    line("Decryption, \\acs{BSGS}", [d.dec(c, "bsgs") for c in CURVES])
    line("Re-randomization", op("re_randomize"))
    line("Scalar mult.\\ (32-bit $k$)", op("scalar_mul_32bit"))
    line("Deserialize and validate", op("deserialize"))
    line("Validate public key", op("validate_public_key"))
    lines.append(r"\midrule")
    line("Scalar mult.\\ ($k=3$)", op("scalar_mul_3"), 1000)
    line("Ciphertext addition", op("add"), 1000)
    line("Ciphertext subtraction", op("subtract"), 1000)
    line("Constant addition", op("add_constant"), 1000)
    line("Serialization", op("serialize"), 1000)
    lines.append(r"\midrule")
    line("Table setup (ms)", [d.setup(c, "table") for c in CURVES])
    line("\\acs{BSGS} setup (ms)", [d.setup(c, "bsgs") for c in CURVES])
    line("Table memory (MiB)", [d.setup(c, "table", "rss_mib") for c in CURVES])
    return "\n".join(lines) + "\n"


def table_gmpy(d: Data) -> str:
    """How many times slower each cost is without gmpy2."""
    rows = [
        ("Key generation", lambda c, a: d.op(c, "keygen", a)),
        ("Encryption", lambda c, a: d.op(c, "encrypt", a)),
        ("Decryption, table", lambda c, a: d.dec(c, "table", arith=a)),
        ("Decryption, \\acs{BSGS}", lambda c, a: d.dec(c, "bsgs", arith=a)),
        ("Ciphertext addition", lambda c, a: d.op(c, "add", a)),
        ("Serialization", lambda c, a: d.op(c, "serialize", a)),
        ("Table setup", lambda c, a: d.setup(c, "table", arith=a)),
        ("\\acs{BSGS} setup", lambda c, a: d.setup(c, "bsgs", arith=a)),
    ]
    lines = []
    for label, source in rows:
        cells = [factor(source(c, "pure") / source(c, "fast")) for c in CURVES]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def table_primitives(d: Data) -> str:
    """Group primitives: direct library operators, this library, batched enumeration."""
    lines = []

    def line(label: str, values: Sequence[float]) -> None:
        lines.append(f"{label} & " + " & ".join(sig(x) for x in values) + r" \\")

    line("Scalar mult., direct operators (ms)",
         [d.prim(c, "op.variable_base_mul") / 1000 for c in CURVES])
    line("Scalar mult., library (ms)",
         [d.prim(c, "lib.variable_base_mul") / 1000 for c in CURVES])
    line("Fixed-base mult., library (ms)",
         [d.prim(c, "lib.fixed_base_mul") / 1000 for c in CURVES])
    lines.append(r"\midrule")
    line("Point addition, direct operators", [d.prim(c, "op.point_add") for c in CURVES])
    line("Point addition, library", [d.prim(c, "lib.point_add") for c in CURVES])
    line("Next point, one addition each",
         [d.prim(c, "lib.sequential_coords_per_point") for c in CURVES])
    line("Next point, batched block", [d.prim(c, "lib.stepper_coords_per_point") for c in CURVES])
    line("Next key only, batched block", [d.prim(c, "lib.stepper_keys_per_point") for c in CURVES])
    return "\n".join(lines) + "\n"


def table_scaling(d: Data, curve: str) -> str:
    bounds = sorted(set(d.bounds("setup", curve, "setup_ms", strategy="table"))
                    | set(d.bounds("setup", curve, "setup_ms", strategy="bsgs")))
    lines = []
    for bound in bounds:
        st, sb = d.setup(curve, "table", bound=bound), d.setup(curve, "bsgs", bound=bound)
        dt, db = d.dec(curve, "table", bound=bound), d.dec(curve, "bsgs", bound=bound)
        q = breakeven(st, sb, dt, db)
        cells = [
            power(bound), sig(st), sig(d.setup(curve, "table", "state_mib", bound=bound)),
            sig(d.cache(curve, "cache_load", "setup_ms", bound)), sig(dt),
            sig(sb), sig(d.setup(curve, "bsgs", "rss_mib", bound=bound), 2), sig(db),
            sig(d.dec(curve, "bsgs", "edge", bound=bound)),
            "--" if missing(q) else whole(math.ceil(q)),
        ]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def table_representations(d: Data, curve: str) -> str:
    names = [("dict_points", "Dictionary of points"),
             ("dict_keys", "Dictionary keyed by $\\key$"),
             ("packed", "Packed fingerprints (ours)")]
    lines = []
    for bound in d.bounds("tables", curve, "packed.rss_mib"):
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{$N=10^{{{exponent(bound)}}}$}} \\\\")
        for variant, label in names:
            rss = d.table(curve, bound, variant, "rss_mib")
            lines.append(" & ".join([
                "\\quad " + label, sig(d.table(curve, bound, variant, "build_ms")), sig(rss),
                whole(rss * 2**20 / bound), sig(d.table(curve, bound, variant, "lookup_us")),
            ]) + r" \\")
        lines.append(r"\addlinespace")
    return "\n".join(lines[:-1]) + "\n"


def table_signed(d: Data, curve: str, bounds: Optional[Sequence[int]] = None) -> str:
    names = [("two_pass", "Two passes over $[0,N]$"),
             ("translated", "Translation to $[0,2N]$"),
             ("negation_map", "Symmetric windows"),
             ("library", "Symmetric windows, batched")]
    lines = []
    for bound in bounds or d.bounds("signed", curve, "two_pass.ms"):
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{$N=10^{{{exponent(bound)}}}$}} \\\\")
        for variant, label in names:
            lines.append(" & ".join([
                "\\quad " + label, whole(d.signed(curve, bound, variant, "entries")),
                whole(d.signed(curve, bound, variant, "probes_mean")),
                whole(d.signed(curve, bound, variant, "probes_max", "max")),
                sig(d.signed(curve, bound, variant, "ms")),
            ]) + r" \\")
        lines.append(r"\addlinespace")
    return "\n".join(lines[:-1]) + "\n"


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def style() -> None:
    """Three type sizes (9/8/7 pt), open frame, outward ticks, embedded fonts."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400, "savefig.bbox": "tight", "axes.linewidth": 0.6,
        "lines.linewidth": 1.2, "lines.markersize": 4,
    })


def _range(ax, position, low, high, color, horizontal=False) -> None:
    if missing(low) or missing(high):
        return
    if horizontal:
        ax.plot([low, high], [position, position], color=color, linewidth=0.8,
                solid_capstyle="butt", zorder=2)
    else:
        ax.plot([position, position], [low, high], color=color, linewidth=0.8,
                solid_capstyle="butt", zorder=2)


def figure_operations(d: Data, curves: Sequence[str] = TWO):
    """Dot plot of operation latency with and without gmpy2."""
    rows = [("ops", "keygen", "Key generation"), ("ops", "encrypt", "Encryption"),
            ("dec", "table", "Decryption (table)"), ("dec", "bsgs", "Decryption (BSGS)"),
            ("ops", "re_randomize", "Re-randomization"),
            ("ops", "scalar_mul_32bit", "Scalar mult. (32-bit k)"),
            ("ops", "add", "Ciphertext addition"),
            ("ops", "add_constant", "Constant addition")]
    marks = {"pure": dict(marker="o", mfc="white", label="Python integers"),
             "fast": dict(marker="o", mfc=C_TABLE, label="gmpy2")}
    fig, axes = plt.subplots(1, len(curves), figsize=(7.0, 2.5), sharex=True, sharey=True,
                             layout="constrained")
    for ax, curve in zip(axes, curves):
        for y, (kind, key, _label) in enumerate(rows):
            for arith, mark in marks.items():
                if kind == "ops":
                    row = d.row("ops", curve, key, arith, "table", BOUND)
                else:
                    row = d.row("decrypt", curve, "uniform", arith, key, BOUND)
                if row is None:
                    continue
                _range(ax, y, row["min"], row["max"], C_TABLE, horizontal=True)
                ax.plot(row["median"], y, linestyle="none", marker=mark["marker"],
                        color=C_TABLE, markerfacecolor=mark["mfc"], markeredgewidth=0.9,
                        markersize=4.5, zorder=3, label=mark["label"] if y == 0 else None)
        ax.set_xscale("log")
        ax.set_title(LABEL[curve])
        ax.set_xlabel("Latency (ms)")
        ax.grid(axis="x", which="major", color="#DDDDDD", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(x=0.08)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label for _k, _key, label in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def figure_scaling(d: Data, curves: Sequence[str] = TWO):
    """Decryption latency against the plaintext bound."""
    series = [("table", "uniform", "Table", dict(color=C_TABLE, marker="o", linestyle="-")),
              ("bsgs", "edge", r"BSGS, $|m| = N$",
               dict(color=C_BSGS, marker="^", linestyle=":")),
              ("bsgs", "uniform", "BSGS, uniform $m$",
               dict(color=C_BSGS, marker="s", linestyle="-")),
              ("bsgs", "small", r"BSGS, $|m| \leq 100$",
               dict(color=C_BSGS, marker="D", linestyle="--", markerfacecolor="white",
                    markersize=6))]
    fig, axes = plt.subplots(1, len(curves), figsize=(7.0, 2.6), sharey=True,
                             layout="constrained")
    for ax, curve in zip(axes, curves):
        for strategy, workload, label, kw in series:
            bounds = [b for b in d.bounds("decrypt", curve, workload, strategy=strategy)
                      if not (workload == "uniform" and (strategy, b) in SPARSE_UNIFORM)]
            if not bounds:
                continue
            rows = [d.row("decrypt", curve, workload, "fast", strategy, b) for b in bounds]
            for bound, row in zip(bounds, rows):
                _range(ax, bound, row["min"], row["max"], kw["color"])
            # The table and the small-plaintext series coincide: the table's smaller filled
            # marker is drawn on top, inside the open diamond.
            kw = dict(dict(markersize=3.5 if strategy == "table" else 4), **kw)
            ax.plot(bounds, [row["median"] for row in rows], label=label,
                    markeredgewidth=0.9, zorder=4 if strategy == "table" else 3, **kw)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(LABEL[curve])
        ax.set_xlabel("Plaintext bound $N$")
        ax.set_xticks([10.0 ** e for e in range(3, 13, 3)])
        ax.grid(which="major", color="#DDDDDD", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(0.05)
    axes[0].set_ylabel("Decryption latency (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    return fig


def figure_setup(d: Data, curve: str = "secp256r1"):
    """Setup time and resident memory of the recovery state against the bound."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), layout="constrained")
    series = [("setup", "table", "{m}", "Table", dict(color=C_TABLE, marker="o", linestyle="-")),
              ("cache", "table", "cache_load.{m}", "Table, loaded from cache",
               dict(color=C_TABLE, marker="D", linestyle="--", markerfacecolor="white")),
              ("setup", "bsgs", "{m}", "BSGS", dict(color=C_BSGS, marker="s", linestyle="-"))]
    for ax, (measure, ylabel) in zip(axes, [("setup_ms", "Setup time (ms)"),
                                            ("rss_mib", "Resident memory added (MiB)")]):
        for group, strategy, pattern, label, kw in series:
            item = pattern.format(m=measure)
            bounds = d.bounds(group, curve, item, strategy=strategy)
            rows = [(b, d.row(group, curve, item, "fast", strategy, b)) for b in bounds]
            # Below about 0.05 MiB a resident-set difference is page-granularity noise.
            floor = 0.05 if measure == "rss_mib" else 0.0
            rows = [(b, r) for b, r in rows if r["median"] > floor]
            if not rows:
                continue
            for bound, row in rows:
                _range(ax, bound, row["min"] if row["min"] > floor else row["median"],
                       row["max"], kw["color"])
            ax.plot([b for b, _ in rows], [r["median"] for _, r in rows], label=label,
                    markersize=4, markeredgewidth=0.9, zorder=3, **kw)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Plaintext bound $N$")
        ax.set_ylabel(ylabel)
        ax.set_xticks([10.0 ** e for e in range(3, 13, 3)])
        ax.grid(which="major", color="#DDDDDD", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(0.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    return fig


def figure_magnitude(d: Data):
    """Individual BSGS decryptions against the plaintext magnitude, both signs."""
    frame = d.magnitude
    if frame.empty:
        return None
    bound = frame["message"].abs().max()
    table_level = d.dec("secp256r1", "table", bound=BOUND)
    fig, ax = plt.subplots(figsize=(3.4, 2.5), layout="constrained")
    for sign, marker, label, fill in ((1, "o", r"BSGS, $m > 0$", C_BSGS),
                                      (-1, "v", r"BSGS, $m < 0$", "white")):
        chosen = frame[(frame["message"] * sign) > 0]
        ax.plot(chosen["message"].abs() / bound, chosen["ms"], linestyle="none", marker=marker,
                color=C_BSGS, markerfacecolor=fill, markersize=3.2, markeredgewidth=0.6,
                label=label, zorder=3)
    if not missing(table_level):
        ax.axhline(table_level, color=C_TABLE, linewidth=1.0, linestyle="--", zorder=2,
                   label="Table")
    ax.set_xlabel(r"Plaintext magnitude $|m| / N$")
    ax.set_ylabel("Decryption latency (ms)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(bottom=0)
    ax.grid(which="major", color="#DDDDDD", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=3, handletextpad=0.3, columnspacing=1.0)
    return fig


FIGURES = {
    "pi_operation_latency": figure_operations,
    "pi_decryption_scaling": figure_scaling,
    "pi_setup_memory": figure_setup,
    "pi_bsgs_magnitude": figure_magnitude,
}


# --------------------------------------------------------------------------- #
# README section
# --------------------------------------------------------------------------- #

def plain(text: str) -> str:
    return text.replace("{,}", ",")


def performance_markdown(d: Data) -> str:
    env = d.environment
    packages = env.get("packages_fast") or {}
    lines = [
        f"Measured on a {env.get('model', 'Raspberry Pi')} "
        f"({env.get('os', '')}, CPython {env.get('python', '')}, "
        f"gmpy2 {packages.get('gmpy2', '')}), `max_message = 100000`. Values are medians over "
        "seven fresh processes, in milliseconds unless stated.",
        "",
        "| | " + " | ".join(LABEL[c] for c in CURVES) + " |",
        "|---|" + "---:|" * len(CURVES),
    ]

    def line(label: str, values: Sequence[float]) -> None:
        lines.append(f"| {label} | " + " | ".join(plain(sig(x)) for x in values) + " |")

    line("Key generation", [d.op(c, "keygen") for c in CURVES])
    line("Encryption", [d.op(c, "encrypt") for c in CURVES])
    line("Decryption, `table`", [d.dec(c, "table") for c in CURVES])
    line("Decryption, `bsgs`", [d.dec(c, "bsgs") for c in CURVES])
    line("Ciphertext addition", [d.op(c, "add") for c in CURVES])
    line("Scalar multiplication (32-bit)", [d.op(c, "scalar_mul_32bit") for c in CURVES])
    line("`table` setup", [d.setup(c, "table") for c in CURVES])
    line("`table` memory (MiB)", [d.setup(c, "table", "rss_mib") for c in CURVES])
    line("`bsgs` setup", [d.setup(c, "bsgs") for c in CURVES])
    line("Encryption without gmpy2", [d.op(c, "encrypt", "pure") for c in CURVES])

    def ratio(source) -> List[float]:
        values = [source(c, "pure") / source(c, "fast") for c in CURVES]
        return [x for x in values if not missing(x)]

    enc = ratio(lambda c, a: d.op(c, "encrypt", a)) + ratio(lambda c, a: d.dec(c, "table", arith=a))
    add = [x for x in (d.op(c, "add", "pure") / d.op(c, "add", "fast") for c in CURVES[:3])
           if not missing(x)]
    ser = ratio(lambda c, a: d.op(c, "serialize", a))
    if enc and add and ser:
        lines += ["",
                  f"With gmpy2, encryption and decryption are {factor(min(enc))} to "
                  f"{factor(max(enc))} times faster than with Python integers, and ciphertext "
                  f"addition on the NIST curves {factor(min(add))} to {factor(max(add))} times. "
                  "Additions on the Edwards curves change little, and serialization is "
                  f"{whole(100 * (1 / max(ser) - 1))} to {whole(100 * (1 / min(ser) - 1))}% "
                  "slower (a few microseconds)."]
    lines += ["", "Scaling with the bound on P-256 (gmpy2):", "",
              "| `max_message` | `table` setup | `table` memory | cached load | `table` decrypt "
              "| `bsgs` setup | `bsgs` decrypt (uniform) | `bsgs` decrypt (worst) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    curve = "secp256r1"
    bounds = sorted(set(d.bounds("setup", curve, "setup_ms", strategy="table"))
                    | set(d.bounds("setup", curve, "setup_ms", strategy="bsgs")))

    def unit(value: float, suffix: str) -> str:
        return "" if missing(value) else f"{plain(sig(value))} {suffix}"

    def time(value: float) -> str:
        if missing(value):
            return ""
        return f"{plain(sig(value))} ms" if value < 1000 else f"{plain(sig(value / 1000))} s"

    for bound in bounds:
        cells = [
            f"10^{exponent(bound)}",
            time(d.setup(curve, "table", bound=bound)),
            unit(d.setup(curve, "table", "state_mib", bound=bound), "MiB"),
            time(d.cache(curve, "cache_load", "setup_ms", bound)),
            time(d.dec(curve, "table", bound=bound)),
            time(d.setup(curve, "bsgs", bound=bound)),
            time(d.dec(curve, "bsgs", bound=bound)),
            time(d.dec(curve, "bsgs", "edge", bound=bound)),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["",
              "Baby-step giant-step latency is proportional to `|m|`: the worst case is "
              "`|m| = max_message`, uniformly distributed plaintexts cost about half of it, and "
              "plaintexts up to `sqrt(max_message)` cost the same as with a table. The uniform "
              "workload at 10^12 has too few plaintexts per process for a meaningful median and "
              "is left blank."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def run(summary: Path, out: Path, figures: bool = True) -> Dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    d = Data(summary)
    values = collect_values(d)
    values.write(out / "paper_values.tex")
    tables = {
        "operations": table_operations(d),
        "gmpy": table_gmpy(d),
        "primitives": table_primitives(d),
        "scaling_P256": table_scaling(d, "secp256r1"),
        "scaling_Ed25519": table_scaling(d, "Ed25519"),
        "representations_P256": table_representations(d, "secp256r1"),
        "representations_Ed25519": table_representations(d, "Ed25519"),
        "signed_P256": table_signed(d, "secp256r1", [10**6, 10**8]),
        "signed_Ed25519": table_signed(d, "Ed25519", [10**6, 10**8]),
    }
    for name, body in tables.items():
        (out / "tables" / f"{name}.tex").write_text(body)
    (out / "performance.md").write_text(performance_markdown(d))
    made = {}
    if figures:
        style()
        for name, draw in FIGURES.items():
            fig = draw(d)
            if fig is not None:
                fig.savefig(out / "figures" / f"{name}.pdf")
                made[name] = fig
    return {"data": d, "values": values, "tables": tables, "figures": made}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("summary", type=Path, help="folder written by summarize.py")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    out = args.out or args.summary
    made = run(args.summary, out, figures=not args.no_figures)
    for fig in made["figures"].values():
        plt.close(fig)
    print(f"wrote {len(made['values'].items)} values, {len(made['tables'])} tables, "
          f"{len(made['figures'])} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
