#!/usr/bin/env python3
"""Reduce the raw output of ``benchmarks/bench.py`` to one small summary.

    python analysis/summarize.py results/pi --out results/summary

Statistics
----------
The statistical unit is the fresh process (``replicate``).  Timed calls inside
a process are technical repetitions and are first reduced to their median
(or, where stated, their mean or maximum); every summary row then gives the
**median, minimum and maximum across processes**.  With seven processes the
range from minimum to maximum is a distribution-free 98.4% confidence
interval for the median (all seven fall on one side of the population median
with probability 2 * 2**-7); with five it is 93.8%, with three 75%.

Outputs
-------
``summary.csv``     one row per measured quantity:
                    group, curve, arith, strategy, bound, item, n, median, min, max
``magnitude.csv``   individual baby-step giant-step decryptions (message, ms)
                    for the figure that plots latency against |m|
``environment.json``  platform, package versions, source digest, temperature

``arith`` is ``fast`` when gmpy2 supplied the field arithmetic and ``pure``
otherwise.  Times are in milliseconds unless the item says ``_us`` or the
group is ``prim`` (microseconds); memory is in MiB.  Values are rounded to
four significant digits; whole numbers are kept exact.

Needs pandas.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

COLUMNS = ["group", "curve", "arith", "strategy", "bound", "item", "n", "median", "min", "max"]
#: Curve, bound and strategy whose individual decryptions feed the magnitude figure.
MAGNITUDE = ("secp256r1", 100_000_000, "bsgs")


def _load(results: Path, name: str) -> pd.DataFrame:
    path = results / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "gmpy2" in frame:
        frame["arith"] = frame["gmpy2"].map({1: "fast", 0: "pure"})
    return frame


def _round(value: float):
    """Four significant digits; whole numbers (counts, byte sizes) stay exact."""
    value = float(value)
    if value.is_integer() and abs(value) < 1e15:
        return int(value)
    return float(f"{value:.4g}")


class Summary:
    def __init__(self) -> None:
        self.rows: List[Dict[str, object]] = []

    def add(self, group: str, frame: pd.DataFrame, keys: List[str], value: str,
            item, inner: str = "median") -> None:
        """Reduce within a process with ``inner``, then summarize across processes.

        ``item`` is a column name or a function of the key row giving the item label.
        """
        if frame.empty:
            return
        per_process = frame.groupby(keys + ["replicate"], dropna=False)[value].agg(inner)
        stats = per_process.groupby(level=list(range(len(keys))), dropna=False).agg(
            ["median", "min", "max", "count"]).reset_index()
        for _, row in stats.iterrows():
            label = item(row) if callable(item) else row[item]
            self.rows.append({
                "group": group, "curve": row["curve"], "arith": row.get("arith", ""),
                "strategy": row.get("strategy", ""),
                "bound": int(row["bound"]) if "bound" in row and pd.notna(row["bound"]) else "",
                "item": label, "n": int(row["count"]),
                "median": _round(row["median"]), "min": _round(row["min"]),
                "max": _round(row["max"]),
            })

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.rows, columns=COLUMNS)
        duplicated = out.duplicated(["group", "curve", "arith", "strategy", "bound", "item"])
        if duplicated.any():
            raise ValueError(f"duplicate summary rows:\n{out[duplicated].head()}")
        return out.sort_values(["group", "curve", "arith", "strategy", "bound", "item"],
                               key=lambda column: column.astype(str)).reset_index(drop=True)


def summarize(results: Path) -> Dict[str, object]:
    out = Summary()
    cfg = ["curve", "arith", "strategy", "bound"]

    ops = _load(results, "ops")
    if not ops.empty:
        ops["ms"] = ops["latency_ns"] / 1e6
        # Operations do not depend on the recovery strategy, except constant
        # addition, which encodes the constant through the solver.
        keep = (ops["strategy"] == "table") | (ops["operation"] == "add_constant")
        out.add("ops", ops[keep], cfg + ["operation"], "ms", "operation")

    dec = _load(results, "decrypt")
    if not dec.empty:
        dec["ms"] = dec["latency_ns"] / 1e6
        boundary = dec["workload"] == "boundary"
        dec.loc[boundary & (dec["message"] == 0), "workload"] = "zero"
        dec.loc[boundary & (dec["message"] != 0), "workload"] = "edge"
        out.add("decrypt", dec, cfg + ["workload"], "ms", "workload")
        uniform = dec[dec["workload"] == "uniform"]
        out.add("decrypt", uniform, cfg, "ms", lambda row: "uniform_mean", inner="mean")

    setup = _load(results, "setup")
    if not setup.empty:
        setup["setup_ms"] = setup["setup_ns"] / 1e6
        setup["rss_mib"] = (setup["rss_after_kb"] - setup["rss_before_kb"]) / 1024
        setup["peak_mib"] = (setup["hwm_after_kb"] - setup["hwm_before_kb"]) / 1024
        setup["state_mib"] = setup["state_bytes"] / 2**20
        setup["file_mib"] = setup["cache_bytes"] / 2**20
        build = setup[setup["mode"] == "build"]
        for measure in ("setup_ms", "rss_mib", "peak_mib", "state_mib"):
            out.add("setup", build.dropna(subset=[measure]), cfg, measure,
                    lambda row, m=measure: m)
        cache = setup[setup["mode"] != "build"]
        for measure in ("setup_ms", "rss_mib", "peak_mib", "file_mib"):
            out.add("cache", cache.dropna(subset=[measure]), cfg + ["mode"], measure,
                    lambda row, m=measure: f"{row['mode']}.{m}")

    prim = _load(results, "primitives")
    if not prim.empty:
        prim["us"] = prim["latency_ns"] / 1e3
        out.add("prim", prim, ["curve", "arith", "impl", "primitive"], "us",
                lambda row: f"{'lib' if row['impl'] == 'library' else 'op'}.{row['primitive']}")

    signed = _load(results, "signed_bsgs")
    if not signed.empty:
        signed["ms"] = signed["latency_ns"] / 1e6
        keys = ["curve", "arith", "bound", "variant"]
        out.add("signed", signed, keys, "ms", lambda row: f"{row['variant']}.ms", inner="mean")
        counted = signed.dropna(subset=["probes"])
        out.add("signed", counted, keys, "probes",
                lambda row: f"{row['variant']}.probes_mean", inner="mean")
        out.add("signed", counted, keys, "probes",
                lambda row: f"{row['variant']}.probes_max", inner="max")
        out.add("signed", signed, keys, "table_entries",
                lambda row: f"{row['variant']}.entries", inner="first")

    tables = _load(results, "tables")
    if not tables.empty:
        tables["build_ms"] = tables["build_ns"] / 1e6
        tables["rss_mib"] = (tables["rss_after_kb"] - tables["rss_before_kb"]) / 1024
        tables["lookup_us"] = tables["latency_ns"] / 1e3
        keys = ["curve", "arith", "bound", "variant"]
        for measure, inner in (("build_ms", "first"), ("rss_mib", "first"),
                               ("lookup_us", "median"), ("entries", "first")):
            out.add("tables", tables, keys, measure,
                    lambda row, m=measure: f"{row['variant']}.{m}", inner=inner)

    sizes = _load(results, "sizes")
    if not sizes.empty:
        first = sizes.groupby("curve").first()
        for curve, row in first.iterrows():
            for column in ("compressed_bytes", "uncompressed_bytes", "tagged_bytes",
                           "public_key_bytes", "private_key_bytes"):
                value = int(row[column])
                out.rows.append({"group": "size", "curve": curve, "arith": "", "strategy": "",
                                 "bound": "", "item": column, "n": 1, "median": value,
                                 "min": value, "max": value})

    magnitude = pd.DataFrame()
    if not dec.empty:
        curve, bound, strategy = MAGNITUDE
        chosen = dec[(dec["curve"] == curve) & (dec["bound"] == bound)
                     & (dec["strategy"] == strategy) & (dec["arith"] == "fast")
                     & dec["workload"].isin(["uniform", "edge"])]
        magnitude = pd.DataFrame({
            "replicate": chosen["replicate"].astype(int),
            "message": chosen["message"].astype("int64"),
            "ms": chosen["ms"].map(_round),
        }).sort_values(["replicate", "message"]).reset_index(drop=True)

    return {"summary": out.frame(), "magnitude": magnitude,
            "environment": environment(results)}


def environment(results: Path) -> Dict[str, object]:
    """Platform description, job counts and the thermal record of the campaign."""
    info: Dict[str, object] = {}
    metas = sorted(results.glob("environment_*.json"))
    identities, starts, ends = set(), [], []
    for path in metas:
        meta = json.loads(path.read_text())
        start = meta["start"]
        identities.add(start.get("source_identity"))
        starts.append(start.get("timestamp"))
        ends.append((meta.get("end") or {}).get("timestamp"))
        if not info or meta.get("campaign") == "curves_fast":
            info.update({key: start.get(key) for key in (
                "model", "revision", "machine", "kernel", "os", "cpu_count", "python",
                "cpu_governors", "cpu_max_khz")})
            info["memory_total"] = (start.get("memory") or {}).get("MemTotal")
        packages = start.get("packages") or {}
        key = "packages_fast" if packages.get("gmpy2") else "packages_pure"
        info[key] = {name: packages.get(name) for name in ("tinyec", "ecdsa", "gmpy2")}
    info["source_identity"] = sorted(i for i in identities if i)
    info["campaign_start"] = min((s for s in starts if s), default=None)
    info["campaign_end"] = max((e for e in ends if e), default=None)

    jobs_path = results / "jobs.csv"
    if jobs_path.exists():
        jobs = pd.read_csv(jobs_path)
        info["jobs"] = int(len(jobs))
        info["jobs_failed"] = int((jobs["returncode"] != 0).sum())
        info["jobs_by_campaign"] = {k: int(v) for k, v in jobs.groupby("campaign").size().items()}
        info["job_seconds_total"] = _round(jobs["elapsed_s"].sum())
        temps = pd.to_numeric(jobs["temp_c"], errors="coerce").dropna()
        if len(temps):
            info["job_start_temp_c"] = [_round(temps.min()), _round(temps.max())]
        info["throttled_flags_at_job_start"] = sorted(
            str(v) for v in jobs["throttled"].dropna().unique())
    info["errors_file_present"] = (results / "errors.csv").exists()

    # monitor.log is written next to the results by the campaign's monitor.
    for candidate in (results / "monitor.log", results.parent / "monitor.log",
                      results.parent.parent / "monitor.log"):
        if candidate.exists():
            temps, flags, freqs = [], set(), set()
            for line in candidate.read_text().splitlines():
                match = re.search(r"temp=(\d+)", line)
                if match:
                    temps.append(int(match.group(1)) / 1000)
                match = re.search(r"throttled=(\S+)", line)
                if match:
                    flags.add(match.group(1))
                match = re.search(r"freq=(\d+)", line)
                if match:
                    freqs.add(int(match.group(1)))
            if temps:
                info["monitor"] = {"samples": len(temps), "temp_c_min": _round(min(temps)),
                                   "temp_c_max": _round(max(temps)),
                                   "throttled_flags": sorted(flags),
                                   "freq_khz_seen": sorted(freqs)}
            break
    return info


def write(result: Dict[str, object], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    result["summary"].to_csv(out / "summary.csv", index=False)
    result["magnitude"].to_csv(out / "magnitude.csv", index=False)
    (out / "environment.json").write_text(
        json.dumps(result["environment"], indent=1, sort_keys=True) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="directory written by bench.py")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or args.results.parent / "summary"
    result = summarize(args.results)
    write(result, out)
    print(f"{len(result['summary'])} summary rows, {len(result['magnitude'])} magnitude rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
