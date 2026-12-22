"""FRTB rules against the Basel text, and the numbers quoted in the learning topics."""
import pytest

from risklab_engine.calcs import run_calc
from risklab_engine.frtb import rules as r


def result(calc_id, **inputs):
    return run_calc(calc_id, inputs)["result"]


def test_girr_correlations_match_mar21_46_table_2():
    table = {(0.25, 0.5): 97.0, (0.25, 5): 56.6, (0.25, 10): 40.0, (0.5, 15): 41.9, (1, 30): 41.9,
             (2, 10): 88.7, (3, 20): 84.4, (5, 30): 86.1, (10, 15): 98.5, (15, 20): 99.0, (15, 30): 97.0}
    for (a, b), pct in table.items():
        assert round(100 * r.girr_tenor_correlation(a, b), 1) == pct


def test_correlation_scenarios():
    assert r.scenario_correlation(0.9, "high") == 1.0
    assert r.scenario_correlation(0.9, "low") == pytest.approx(0.8)
    assert r.scenario_correlation(0.5, "low") == pytest.approx(0.375)


def test_sbm_worked_example_and_binding_scenario():
    out = result("sbm_girr_delta")
    assert (round(out["low"]), round(out["medium"]), round(out["high"])) == (1_790_646, 1_594_449, 1_370_447)
    assert out["binding_scenario"] == "low"
    assert result("sbm_girr_delta", usd_10y=20_000)["binding_scenario"] == "high"


def test_sbm_alternative_sb_keeps_total_non_negative():
    # Long and short buckets with small K_b: raw S_b would give a negative total
    assert r.sbm_across([(1.0, 10.0), (1.0, -10.0)], "medium") == pytest.approx(1.0)


def test_drc_worked_example_offset_and_seniority():
    assert result("drc_nonsec")["drc"] == pytest.approx(885_652.17, abs=0.01)
    assert result("drc_nonsec", same_issuer=True)["drc"] == pytest.approx(375_000)
    refused = result("drc_nonsec", same_issuer=True, long_seniority="equity")
    assert refused["offset_applied"] is False
    assert r.can_offset("senior", "equity") and not r.can_offset("equity", "senior")
    assert r.maturity_weight(1 / 12) == 0.25 and r.maturity_weight(0.5) == 0.5 and r.maturity_weight(7) == 1


@pytest.mark.parametrize("inputs,passes", [
    ({}, False), ({"gap_days": 55}, True), ({"observations": 50}, True),
    ({"observations": 24, "gap_days": 0}, True), ({"observations": 23, "gap_days": 0}, False),
    ({"observations": 100, "gap_days": 120}, True),
])
def test_rfet(inputs, passes):
    assert result("rfet_check", **inputs)["passes_rfet"] is passes


@pytest.mark.parametrize("k,zone,m", [(0, "green", 1.5), (4, "green", 1.5), (5, "amber", 1.7), (6, "amber", 1.76),
                                      (7, "amber", 1.83), (8, "amber", 1.88), (9, "amber", 1.92), (10, "red", 2.0), (25, "red", 2.0)])
def test_backtesting_zones(k, zone, m):
    assert r.backtest_zone(k) == (zone, m)


def test_backtesting_probabilities_and_desk_limits():
    out = result("backtest_traffic_light")
    assert out["false_alarm_rate"] == pytest.approx(0.108, abs=5e-4)
    assert out["bad_model_stays_green"] == pytest.approx(0.439, abs=5e-4)
    assert out["prob_if_model_right"] == pytest.approx(0.041, abs=5e-4)
    assert result("backtest_traffic_light", desk_exceptions_99=12, desk_exceptions_975=30)["desk_passes"] is True
    assert result("backtest_traffic_light", desk_exceptions_99=13)["desk_passes"] is False
    assert result("backtest_traffic_light", desk_exceptions_975=31)["desk_passes"] is False


@pytest.mark.parametrize("inputs,rho,ks,zone", [
    ({}, 0.947, 0.032, "green"), ({"unexplained": 0.75}, 0.773, 0.036, "amber"),
    ({"unexplained": 1.0}, 0.673, 0.032, "red"), ({"vol_ratio": 0.7}, 0.947, 0.132, "red"),
])
def test_pla_worked_example(inputs, rho, ks, zone):
    out = result("pla_test", **inputs)
    assert (round(out["spearman"], 3), round(out["ks"], 3), out["zone"]) == (rho, ks, zone)


def test_pla_thresholds():
    assert r.pla_zone(0.80, 0.05) == "amber" and r.pla_zone(0.81, 0.09) == "amber"
    assert r.pla_zone(0.70, 0.12) == "amber" and r.pla_zone(0.69, 0.01) == "red" and r.pla_zone(0.99, 0.121) == "red"


def test_ima_capital_worked_example():
    out = result("ima_capital")
    assert out["c_a"] == pytest.approx(72.36e6)
    assert out["surcharge"] == pytest.approx(5.6067e6, rel=1e-4)
    assert out["total_capital"] == pytest.approx(116.9667e6, rel=1e-6)
    assert out["rwa"] == pytest.approx(12.5 * out["total_capital"])
    assert out["total_capital"] - result("ima_capital", exceptions=0)["total_capital"] == pytest.approx(7.8e6)


def test_ima_capital_can_exceed_sa():
    out = result("ima_capital", imcc_avg=80e6)
    assert out["surcharge"] == 0 and out["total_capital"] > out["sa_all_desks"]
