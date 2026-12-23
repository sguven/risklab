"""Foundation calculations: identities, and the numbers quoted in the learning topics."""
import pytest

from risklab_engine.calcs import run_calc


def result(calc_id, **inputs):
    return run_calc(calc_id, inputs)["result"]


def test_diversification():
    out = result("factor_var")
    assert out["portfolio_var"] == pytest.approx(2_114_291, abs=1)
    assert out["stressed_correlation_var"] == pytest.approx(2_824_382, abs=1)
    one = result("factor_var", correlation=1.0)
    assert one["portfolio_var"] == pytest.approx(one["sum_of_standalone"])


def test_option_explain():
    out = result("option_explain")
    assert [round(out[k]) for k in ("delta_pnl", "gamma_pnl", "vega_pnl", "theta_pnl", "explained_pnl", "actual_pnl", "unexplained_pnl")] \
        == [-27018, 6118, 4828, -310, -16382, -17068, -686]
    small = result("option_explain", spot_move=-0.01, vol_move=0)
    assert abs(small["unexplained_pnl"]) < 0.005 * abs(small["actual_pnl"])


def test_bond_matches_numeric_derivatives():
    out = result("bond_rate_risk")
    assert (round(out["price"]), round(out["dv01"]), round(out["actual_pnl"])) == (9_600_907, 7_791, -742_951)
    up, down = result("bond_rate_risk", shock_bp=1)["actual_pnl"], result("bond_rate_risk", shock_bp=-1)["actual_pnl"]
    assert out["dv01"] == pytest.approx((down - up) / 2, rel=1e-6)
    assert out["convexity"] == pytest.approx((up + down) / out["price"] / 1e-8, rel=1e-4)
    assert out["duration_pnl"] < out["actual_pnl"] < 0  # convexity helps the holder


def test_credit_bond():
    out = result("credit_bond")
    assert out["price"] == pytest.approx(10_000_000)  # coupon equals yield
    assert (round(out["cs01"]), round(out["spread_pnl"]), round(out["jump_to_default_pnl"])) == (4264, -415_830, -6_000_000)
    assert out["implied_pd_to_maturity"] == pytest.approx(0.1535, abs=1e-4)


def test_equity_hedge_leaves_specific_risk():
    out = result("equity_hedge")
    assert out["market_var"] == 0 and out["total_var"] == pytest.approx(out["specific_var"])
    assert round(out["unhedged_var"]) == 411_573 and out["var_reduction"] == pytest.approx(0.32, abs=0.005)


def test_flat_commodity_spread_still_loses():
    out = result("commodity_curve")
    assert out["net_units"] == 0 and out["total_pnl"] == -400_000 and out["curve_shape"] == "backwardation"


def test_stress_and_reverse_stress():
    out = result("stress_scenario")
    assert out["stress_pnl"] == -6_575_000
    m = out["severity_reaching_limit"]
    assert m == pytest.approx(1.84, abs=0.005)
    assert result("stress_scenario", severity=m)["stress_pnl"] == pytest.approx(-15_000_000)
    assert result("stress_scenario", severity=2)["biggest_loss_driver"] == "equity gamma"
    never = result("stress_scenario", dv01=0, cs01=0, equity_delta=0, equity_gamma=0, fx_delta=0, vega=0)
    assert never["severity_reaching_limit"] == "never"


def test_monte_carlo():
    hedged, naked = result("mc_option_var"), result("mc_option_var", delta_hedged=False)
    assert hedged["delta_normal_var"] == 0 and round(hedged["var"]) == 38_846 and round(hedged["es"]) == 48_045
    assert round(naked["var"]) == 228_169 and round(naked["delta_normal_var"]) == 193_440
    assert result("mc_option_var", n_paths=20_000)["relative_error"] < 0.02


def test_basel25_book_switch_and_ratios():
    assert result("basel25_capital")["total_capital"] == 87_000_000
    assert result("basel25_capital", multiplier=4)["total_capital"] == 111_000_000
    sw = result("book_switch")
    assert sw["surcharge"] == 6_000_000 and sw["benefit_allowed"] == 0 and sw["surcharge_remaining"] == pytest.approx(3_600_000)
    assert result("book_switch", trading_after=30e6)["surcharge"] == 0
    cap = result("capital_ratio")
    assert cap["rwa"] == pytest.approx(442.25) and cap["floor_binds"] is True
    assert result("capital_ratio", market_capital=8)["cet1_ratio"] == cap["cet1_ratio"]
    assert result("capital_ratio", credit_rwa_sa=400)["floor_binds"] is False


def test_exercise_defaults_used_by_overview_topics():
    out = result("ima_capital", exceptions=2, sa_green=120e6, sa_amber=0)
    assert out["total_capital"] == 102_000_000 and out["saving_vs_sa"] == pytest.approx(0.30, abs=0.005)
    assert result("rfet_check", observations=30, gap_days=75)["passes_rfet"] is False
    assert result("rfet_check", observations=80, gap_days=75)["passes_rfet"] is True
    assert result("rfet_check", observations=30, gap_days=45)["passes_rfet"] is True
