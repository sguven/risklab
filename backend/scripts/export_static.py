"""Export a static snapshot of the RiskLab API for the GitHub Pages build.

Writes ``frontend/lib/data/snapshot.json`` (every read endpoint) and
``frontend/lib/data/fixtures.json`` (engine outputs for parity-testing the TypeScript port).

Usage:  python backend/scripts/export_static.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from risklab_api.main import app  # noqa: E402
from risklab_engine.calcs import REGISTRY, run_calc  # noqa: E402

OUT = ROOT / "frontend" / "lib" / "data"

# Extra parity cases beyond the defaults (deterministic calcs are compared exactly,
# simulated ones statistically — see frontend/scripts/parity.ts).
PARITY_CASES = {
    "var_es_parametric": [{}, {"position_value": 5e6, "daily_vol": 0.02, "confidence": 0.975, "horizon_days": 10}],
    "liquidity_horizon_scaling": [{}, {"es_base": 100, "es_lh20": 100, "es_lh40": 100, "es_lh60": 100, "es_lh120": 100, "single_horizon": 120},
                                  {"es_base": 1e6, "es_lh20": 5e5, "es_lh40": 3e5, "es_lh60": 3e5, "es_lh120": 0, "single_horizon": 20}],
    "fx_option_gk": [{}, {"option": "put"}, {"spot": 30, "strike": 31, "days": 90, "r_dom": 0.40, "r_for": 0.05, "vol": 0.15, "notional": 1e6, "option": "call"}],
    "var_es_historical": [{"n_scenarios": 20000, "confidence": 0.975}, {"n_scenarios": 20000, "confidence": 0.99, "distribution": "student_t", "df": 4}],
    "historical_var_fx": [{"n_days": 2000}],
    "factor_var": [{}, {"correlation": -0.4, "stress_correlation": 1.0}],
    "option_explain": [{}, {"spot_move": -0.2, "contracts": -5000}, {"days": 5, "days_passed": 4, "strike": 110}],
    "bond_rate_risk": [{}, {"shock_bp": 300, "maturity": 30}, {"face": 0}],
    "credit_bond": [{}, {"spread_bp": 0}, {"spread_bp": 800, "recovery": 0.2, "maturity": 1}],
    "equity_hedge": [{}, {"hedge": 0}, {"hedge": 1.5, "beta": -0.3}],
    "commodity_curve": [{}, {"far_units": 0, "far_price": 80}],
    "stress_scenario": [{}, {"severity": 2}, {"scenario": "rates_up", "equity_gamma": 0}, {"scenario": "stagflation", "equity_gamma": 50000}],
    "mc_option_var": [{}, {"delta_hedged": False, "n_paths": 5005}, {"n_paths": 200, "days": 5, "confidence": 0.95}],
    "basel25_capital": [{}, {"var_latest": 30e6, "crm": 5e6, "multiplier": 3.5}],
    "book_switch": [{}, {"trading_after": 60e6}, {"years_elapsed": 9}],
    "capital_ratio": [{}, {"credit_rwa_sa": 400}, {"cet1": 15, "additional_tier1": 0, "tier2": 0}],
    "sbm_girr_delta": [{}, {"usd_10y": 20000}, {"usd_10y": -25000, "eur_10y": 0},
                       {"usd_2y": 10000, "usd_5y": -9000, "usd_30y": 4000, "eur_5y": -30000, "eur_10y": -8000, "reduced_weights": False}],
    "drc_nonsec": [{}, {"same_issuer": True}, {"same_issuer": True, "long_seniority": "equity"},
                   {"long_maturity": 0.1, "short_maturity": 0.5, "long_seniority": "covered_bond", "long_rating": "AAA", "short_rating": "CCC"},
                   {"long_notional": 0, "short_notional": 0}],
    "rfet_check": [{}, {"observations": 24, "gap_days": 0}, {"observations": 100, "gap_days": 120}, {"observations": 365, "gap_days": 180, "gap_start": 300}],
    "backtest_traffic_light": [{}, {"actual_exceptions": 0, "hypothetical_exceptions": 0}, {"actual_exceptions": 12, "desk_exceptions_99": 13},
                               {"hypothetical_exceptions": 9, "true_coverage": 0.95, "desk_exceptions_975": 31}],
    "pla_test": [{}, {"unexplained": 0.75}, {"vol_ratio": 0.7}, {"bias": -0.4, "seed": 99999}, {"unexplained": 0, "vol_ratio": 1.0}],
    "ima_capital": [{}, {"exceptions": 0}, {"exceptions": 12}, {"imcc_avg": 80e6}, {"sa_green": 0, "sa_amber": 0}],
}


def main() -> None:
    c = TestClient(app)
    get = lambda u: c.get(u).json()  # noqa: E731
    paths = get("/api/learn/paths")
    chapters = get("/api/regulatory/chapters")
    snapshot = {
        "health": get("/api/health"),
        "paths": paths,
        "topics": {t["slug"]: get(f"/api/learn/topics/{t['slug']}") for p in paths for t in p["topics"] if t["authored"]},
        "chapters": chapters,
        "chapter_details": {ch["code"]: get(f"/api/regulatory/chapters/{ch['code']}") for ch in chapters},
        "provisions": {p["id"]: get(f"/api/regulatory/provisions/{p['id']}")
                       for ch in chapters for p in get(f"/api/regulatory/chapters/{ch['code']}")["provisions"]},
        "graph": get("/api/regulatory/graph"),
        "calcs": get("/api/calc"),
        "dashboard": get("/api/dashboard"),
    }
    def slim(out: dict) -> dict:
        # drop long arrays (scenario vectors) from fixtures; parity compares statistics, not paths
        res = {k: v for k, v in out["result"].items() if not (isinstance(v, list) and len(v) > 100)}
        res["_n_pnl"] = next((len(v) for v in out["result"].values() if isinstance(v, list) and len(v) > 100), None)
        return {"result": res, "validation_label": out["validation_label"]}

    fixtures = [{"calc_id": cid, "inputs": inp, "expected": slim(run_calc(cid, inp))}
                for cid, cases in PARITY_CASES.items() for inp in cases]
    assert set(PARITY_CASES) == set(REGISTRY), "every registered calc needs parity cases"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=0))
    (OUT / "fixtures.json").write_text(json.dumps(fixtures, ensure_ascii=False, indent=0))
    print(f"snapshot: {len(snapshot['topics'])} topics, {len(snapshot['provisions'])} provisions, "
          f"{len(snapshot['calcs'])} calcs → {OUT}")
    print(f"fixtures: {len(fixtures)} parity cases")


if __name__ == "__main__":
    main()
