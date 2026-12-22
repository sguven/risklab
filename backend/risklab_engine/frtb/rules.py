"""SBM, DRC, RFET, backtesting, PLA and IMA aggregation rules (no I/O beyond parameter files)."""
from __future__ import annotations

import json
from math import exp, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtri

_PARAMS = Path(__file__).resolve().parents[1] / "params"


def _load(name: str) -> dict[str, Any]:
    return json.loads((_PARAMS / name).read_text(encoding="utf-8"))


MAR21 = _load("mar21_girr_delta.json")
MAR22 = _load("mar22_drc.json")
MAR31 = _load("mar31_rfet.json")
MAR32 = _load("mar32_tests.json")
MAR33 = _load("mar33_capital.json")


# ------------------------------------------------------------------ MAR21: SBM, GIRR delta
def girr_risk_weight(tenor: float, reduced: bool) -> float:
    rw = MAR21["tenor_risk_weights"][f"{tenor:g}"]
    return rw / sqrt(2) if reduced else rw


def girr_tenor_correlation(t1: float, t2: float) -> float:
    """MAR21.46 Table 2 (footnote formula), same curve."""
    return max(exp(-MAR21["theta"] * abs(t1 - t2) / min(t1, t2)), MAR21["tenor_correlation_floor"])


def scenario_correlation(c: float, scenario: str) -> float:
    """MAR21.6 correlation scenarios."""
    if scenario == "high":
        return min(MAR21["high_multiplier"] * c, 1.0)
    if scenario == "low":
        return max(2 * c - 1, MAR21["low_multiplier"] * c)
    return c


def sbm_bucket(ws: dict[float, float], scenario: str) -> float:
    """K_b of MAR21.4(4)."""
    total = 0.0
    for k, wk in ws.items():
        for m, wm in ws.items():
            rho = 1.0 if k == m else scenario_correlation(girr_tenor_correlation(k, m), scenario)
            total += rho * wk * wm
    return sqrt(max(0.0, total))


def sbm_across(buckets: list[tuple[float, float]], scenario: str) -> float:
    """MAR21.4(5): ``buckets`` holds (K_b, sum of weighted sensitivities)."""
    gamma = scenario_correlation(MAR21["cross_bucket_gamma"], scenario)

    def total(s: list[float]) -> float:
        cross = sum(gamma * s[i] * s[j] for i in range(len(s)) for j in range(len(s)) if i != j)
        return sum(k * k for k, _ in buckets) + cross

    value = total([s for _, s in buckets])
    if value < 0:
        value = total([max(min(s, k), -k) for k, s in buckets])
    return sqrt(max(0.0, value))


# ------------------------------------------------------------------ MAR22: default risk
def gross_jtd(notional: float, price: float, seniority: str, long: bool) -> float:
    """MAR22.11. ``notional`` is positive; ``price`` is market value as a fraction of par."""
    signed = notional if long else -notional
    raw = MAR22["lgd"][seniority] * signed + signed * (price - 1)
    return max(raw, 0.0) if long else min(raw, 0.0)


def maturity_weight(years: float) -> float:
    return min(max(years, MAR22["maturity_floor_years"]), 1.0)


def can_offset(long_seniority: str, short_seniority: str) -> bool:
    rank = MAR22["seniority_rank"]
    return rank[short_seniority] <= rank[long_seniority]


# ------------------------------------------------------------------ MAR31: RFET
def observation_days(n: int, gap_start: int, gap_days: int) -> list[int]:
    """Evenly spread ``n`` observations over the year outside one blackout; one per day at most."""
    available = MAR31["year_days"] - gap_days
    days = {(2 * i + 1) * available // (2 * n) for i in range(n)}
    return sorted(d + gap_days if d >= gap_start else d for d in days)


def min_in_window(days: list[int]) -> int:
    w = MAR31["window_days"]
    return min(sum(1 for d in days if s <= d < s + w) for s in range(MAR31["year_days"] - w + 1))


# ------------------------------------------------------------------ MAR32: backtesting and PLA
def backtest_zone(exceptions: int) -> tuple[str, float]:
    m = MAR32["multipliers"][min(exceptions, MAR32["red_from"])]
    zone = "red" if exceptions >= MAR32["red_from"] else "amber" if exceptions >= MAR32["amber_from"] else "green"
    return zone, m


def binomial_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), summed directly so small tails keep their precision."""
    if k <= 0:
        return 1.0
    pmf, total = (1 - p) ** n, 0.0
    for i in range(n + 1):
        if i >= k:
            total += pmf
        pmf *= (n - i) / (i + 1) * p / (1 - p)
    return total


def lcg_normals(seed: int, n: int) -> np.ndarray:
    """Normals from a Park-Miller generator, so Python and TypeScript draw the same path."""
    x = seed * 7919 % 2147483647 or 1
    out = np.empty(n)
    for i in range(n + 10):
        x = 48271 * x % 2147483647
        if i >= 10:
            out[i - 10] = x / 2147483647
    return ndtri(out)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    grid = np.concatenate([a, b])
    fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def pla_zone(rho: float, ks: float) -> str:
    t = MAR32["pla"]
    if rho < t["spearman_red"] or ks > t["ks_red"]:
        return "red"
    if rho > t["spearman_green"] and ks < t["ks_green"]:
        return "green"
    return "amber"
