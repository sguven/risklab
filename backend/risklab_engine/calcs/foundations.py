"""Input models and run functions for the foundation topics (registered in ``registry.py``)."""
from __future__ import annotations

from math import erf, exp, log, pi, sqrt
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.special import ndtr

from risklab_engine.core.trace import CalcTrace
from risklab_engine.frtb.rules import lcg_normals
from risklab_engine.var_es import historical_es, historical_var, normal_z

Out = tuple[dict[str, Any], CalcTrace]


def _cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def _pdf(x: float) -> float:
    return exp(-x * x / 2) / sqrt(2 * pi)


def _d1(s: float, k: float, vol: float, t: float, rate: float) -> float:
    return (log(s / k) + (rate + vol * vol / 2) * t) / (vol * sqrt(t))


def _call(s: float, k: float, vol: float, t: float, rate: float) -> float:
    if t <= 0:
        return max(s - k, 0.0)
    d1 = _d1(s, k, vol, t, rate)
    return s * _cdf(d1) - k * exp(-rate * t) * _cdf(d1 - vol * sqrt(t))


# ---------------------------------------------------------------- diversification
class FactorVarInputs(BaseModel):
    rates_risk: float = Field(400_000, ge=0, description="1-day P&L standard deviation from interest rates")
    equity_risk: float = Field(600_000, ge=0, description="1-day P&L standard deviation from equities")
    fx_risk: float = Field(300_000, ge=0, description="1-day P&L standard deviation from FX")
    correlation: float = Field(0.2, ge=-0.4, le=1, description="Correlation between each pair, normal markets")
    stress_correlation: float = Field(0.8, ge=-0.4, le=1, description="Correlation between each pair, stressed markets")
    confidence: float = Field(0.99, ge=0.9, le=0.999, description="One-tailed confidence level")


def run_factor_var(p: FactorVarInputs) -> Out:
    t = CalcTrace()
    z = normal_z(p.confidence)
    s = [p.rates_risk, p.equity_risk, p.fx_risk]
    t.add("Normal quantile", z, formula=r"z_\alpha=\Phi^{-1}(\alpha)", inputs={"alpha": p.confidence})
    alone = [z * x for x in s]
    t.add("Sum of standalone VaRs", sum(alone), formula=r"\sum_i z_\alpha\sigma_i",
          inputs={"rates": alone[0], "equity": alone[1], "fx": alone[2]})

    def total(rho: float) -> float:
        squares = sum(x * x for x in s)
        cross = 2 * (s[0] * s[1] + s[0] * s[2] + s[1] * s[2])
        return z * sqrt(max(0.0, squares + rho * cross))

    normal, stressed = total(p.correlation), total(p.stress_correlation)
    t.add("Portfolio VaR, normal correlation", normal,
          formula=r"z_\alpha\sqrt{\sum_i\sigma_i^2+\rho\sum_{i\ne j}\sigma_i\sigma_j}", inputs={"rho": p.correlation})
    t.add("Portfolio VaR, stressed correlation", stressed, inputs={"rho": p.stress_correlation})
    t.warn("Normal P&L and one common correlation; real books have a full correlation matrix and fatter tails.")
    return {"portfolio_var": normal, "stressed_correlation_var": stressed, "sum_of_standalone": sum(alone),
            "diversification_benefit": 1 - normal / sum(alone) if sum(alone) else 0.0,
            "benefit_under_stress": 1 - stressed / sum(alone) if sum(alone) else 0.0}, t


# ---------------------------------------------------------------- P&L explain
class OptionExplainInputs(BaseModel):
    spot: float = Field(100, gt=0, description="Spot price")
    strike: float = Field(100, gt=0, description="Strike price")
    vol: float = Field(0.2, ge=0.05, le=1, description="Implied volatility")
    days: int = Field(60, ge=5, le=730, description="Days to expiry")
    contracts: float = Field(10_000, description="Number of calls held (negative if sold)")
    spot_move: float = Field(-0.05, ge=-0.4, le=0.4, description="Spot move as a fraction")
    vol_move: float = Field(0.03, ge=-0.04, le=0.5, description="Change in implied volatility (0.03 is 3 points)")
    days_passed: int = Field(1, ge=0, le=4, description="Days between the two valuations")


def run_option_explain(p: OptionExplainInputs) -> Out:
    t = CalcTrace()
    rate, tt, dt = 0.03, p.days / 365, p.days_passed / 365
    ds = p.spot * p.spot_move
    v0 = _call(p.spot, p.strike, p.vol, tt, rate)
    v1 = _call(p.spot + ds, p.strike, p.vol + p.vol_move, tt - dt, rate)
    actual = p.contracts * (v1 - v0)
    t.add("Full revaluation P&L", actual, formula=r"N\,[V(S+dS,\sigma+d\sigma,t+dt)-V(S,\sigma,t)]", inputs={"before": v0, "after": v1})
    d1 = _d1(p.spot, p.strike, p.vol, tt, rate)
    d2 = d1 - p.vol * sqrt(tt)
    delta, gamma = _cdf(d1), _pdf(d1) / (p.spot * p.vol * sqrt(tt))
    vega = p.spot * _pdf(d1) * sqrt(tt)
    theta = -p.spot * _pdf(d1) * p.vol / (2 * sqrt(tt)) - rate * p.strike * exp(-rate * tt) * _cdf(d2)
    parts = {"delta_pnl": p.contracts * delta * ds, "gamma_pnl": p.contracts * gamma * ds * ds / 2,
             "vega_pnl": p.contracts * vega * p.vol_move, "theta_pnl": p.contracts * theta * dt}
    t.add("Delta", parts["delta_pnl"], formula=r"N\,\Delta\,dS", inputs={"delta": delta, "dS": ds})
    t.add("Gamma", parts["gamma_pnl"], formula=r"\tfrac12 N\,\Gamma\,dS^2", inputs={"gamma": gamma})
    t.add("Vega", parts["vega_pnl"], formula=r"N\,\mathcal V\,d\sigma", inputs={"vega": vega})
    t.add("Theta", parts["theta_pnl"], formula=r"N\,\Theta\,dt", inputs={"theta": theta})
    explained = sum(parts.values())
    t.add("Unexplained", actual - explained, formula=r"\text{actual}-\text{explained}")
    t.warn("European call under Black-Scholes with a 3% rate and no dividends.")
    return {"actual_pnl": actual, **parts, "explained_pnl": explained, "unexplained_pnl": actual - explained}, t


# ---------------------------------------------------------------- bonds
def _bond(face: float, coupon: float, y: float, years: int) -> float:
    c, df = face * coupon / 2, 1 / (1 + y / 2)
    return sum(c * df**k for k in range(1, 2 * years + 1)) + face * df ** (2 * years)


class BondRateInputs(BaseModel):
    face: float = Field(10_000_000, ge=0, description="Face value")
    coupon: float = Field(0.04, ge=0, le=0.15, description="Annual coupon rate, paid twice a year")
    yield_rate: float = Field(0.045, ge=0.001, le=0.2, description="Yield to maturity")
    maturity: int = Field(10, ge=1, le=30, description="Years to maturity")
    shock_bp: float = Field(100, ge=-300, le=500, description="Parallel yield move in basis points")


def run_bond_rate(p: BondRateInputs) -> Out:
    t = CalcTrace()
    y = p.yield_rate
    price = _bond(p.face, p.coupon, y, p.maturity)
    t.add("Price today", price, formula=r"P=\sum_k \frac{c/2}{(1+y/2)^k}+\frac{F}{(1+y/2)^{2T}}", inputs={"y": y})
    c, df, n = p.face * p.coupon / 2, 1 / (1 + y / 2), 2 * p.maturity
    flows = [(k, c + (p.face if k == n else 0.0)) for k in range(1, n + 1)]
    dur = sum(k / 2 * cf * df**k for k, cf in flows) * df / price if price else 0.0
    conv = sum(k * (k + 1) / 4 * cf * df**k for k, cf in flows) * df * df / price if price else 0.0
    t.add("Modified duration", dur, formula=r"D=-\frac1P\frac{dP}{dy}")
    t.add("Convexity", conv, formula=r"C=\frac1P\frac{d^2P}{dy^2}")
    dv01 = dur * price * 0.0001
    t.add("DV01: loss for one basis point", dv01, formula=r"D\,P\times0.0001")
    dy = p.shock_bp / 10_000
    actual = _bond(p.face, p.coupon, y + dy, p.maturity) - price
    linear = -dur * price * dy
    curved = linear + 0.5 * conv * price * dy * dy
    t.add("P&L by full repricing", actual, inputs={"dy": dy})
    t.add("P&L by duration alone", linear, formula=r"-D\,P\,dy")
    t.add("P&L by duration and convexity", curved, formula=r"-D\,P\,dy+\tfrac12 C\,P\,dy^2")
    if y + dy <= -1:
        t.warn("The shocked yield is outside the meaningful range.")
    t.warn("Parallel yield move; a curve that changes shape needs one sensitivity per tenor.")
    return {"price": price, "modified_duration": dur, "convexity": conv, "dv01": dv01, "actual_pnl": actual,
            "duration_pnl": linear, "duration_convexity_pnl": curved}, t


class CreditBondInputs(BaseModel):
    face: float = Field(10_000_000, ge=0, description="Face value")
    coupon: float = Field(0.06, ge=0, le=0.2, description="Annual coupon rate, paid twice a year")
    maturity: int = Field(5, ge=1, le=30, description="Years to maturity")
    risk_free: float = Field(0.04, ge=0.001, le=0.15, description="Risk-free yield")
    spread_bp: float = Field(200, ge=0, le=3000, description="Credit spread in basis points")
    recovery: float = Field(0.4, ge=0, le=0.9, description="Share of face value recovered at default")
    spread_shock_bp: float = Field(100, ge=-500, le=2000, description="Spread move in basis points")


def run_credit_bond(p: CreditBondInputs) -> Out:
    t = CalcTrace()
    y = p.risk_free + p.spread_bp / 10_000
    price = _bond(p.face, p.coupon, y, p.maturity)
    t.add("Price", price, formula=r"y=r+s", inputs={"r": p.risk_free, "s": p.spread_bp / 10_000})
    cs01 = price - _bond(p.face, p.coupon, y + 0.0001, p.maturity)
    t.add("CS01: loss if the spread widens 1bp", cs01, formula=r"P(s)-P(s+0.0001)")
    shock = _bond(p.face, p.coupon, y + p.spread_shock_bp / 10_000, p.maturity) - price
    t.add("P&L of the spread move", shock, inputs={"shock_bp": p.spread_shock_bp})
    hazard = p.spread_bp / 10_000 / (1 - p.recovery)
    t.add("Default intensity implied by the spread", hazard, formula=r"\lambda\approx\frac{s}{1-R}", inputs={"R": p.recovery})
    pd1, pdt = 1 - exp(-hazard), 1 - exp(-hazard * p.maturity)
    t.add("Implied chance of default before maturity", pdt, formula=r"1-e^{-\lambda T}", inputs={"T": p.maturity})
    jtd = p.recovery * p.face - price
    t.add("P&L if the issuer defaults today", jtd, formula=r"R\,F-P")
    t.warn("Implied default probabilities are risk-neutral: they include a risk premium and overstate observed default rates.")
    return {"price": price, "cs01": cs01, "spread_pnl": shock, "jump_to_default_pnl": jtd,
            "implied_pd_1y": pd1, "implied_pd_to_maturity": pdt}, t


# ---------------------------------------------------------------- equity
class EquityHedgeInputs(BaseModel):
    position: float = Field(10_000_000, ge=0, description="Long stock position, market value")
    beta: float = Field(1.3, ge=-0.5, le=3, description="Beta to the index")
    market_vol: float = Field(0.01, ge=0.001, le=0.1, description="Daily index volatility")
    specific_vol: float = Field(0.012, ge=0, le=0.1, description="Daily volatility specific to the stock")
    hedge: float = Field(1, ge=0, le=1.5, description="Index futures sold, as a multiple of beta × position")
    confidence: float = Field(0.99, ge=0.9, le=0.999, description="One-tailed confidence level")


def run_equity_hedge(p: EquityHedgeInputs) -> Out:
    t = CalcTrace()
    z = normal_z(p.confidence)
    exposure = p.position * p.beta
    futures = 0.0 - p.hedge * exposure
    t.add("Beta-weighted exposure", exposure, formula=r"\beta V", inputs={"beta": p.beta})
    t.add("Index futures", futures, formula=r"-h\,\beta V", inputs={"h": p.hedge})
    market = z * abs(exposure + futures) * p.market_vol
    specific = z * p.position * p.specific_vol
    t.add("Market VaR after the hedge", market, formula=r"z_\alpha\,|1-h|\,|\beta| V\sigma_m")
    t.add("Stock-specific VaR", specific, formula=r"z_\alpha V\sigma_\varepsilon")
    total = sqrt(market**2 + specific**2)
    before = sqrt((z * exposure * p.market_vol) ** 2 + specific**2)
    t.add("Total VaR", total, formula=r"\sqrt{\mathrm{VaR}_m^2+\mathrm{VaR}_\varepsilon^2}")
    t.warn("One-factor model with stable beta; betas drift and rise together in sell-offs.")
    return {"total_var": total, "unhedged_var": before, "market_var": market, "specific_var": specific,
            "futures_notional": futures, "var_reduction": 1 - total / before if before else 0.0}, t


# ---------------------------------------------------------------- commodity
class CommodityCurveInputs(BaseModel):
    near_price: float = Field(75, gt=0, description="Near-month futures price")
    far_price: float = Field(71, gt=0, description="Far-month futures price")
    months_between: int = Field(6, ge=1, le=36, description="Months between the two contracts")
    near_units: float = Field(-100_000, description="Near-month units (negative is short)")
    far_units: float = Field(100_000, description="Far-month units (negative is short)")
    parallel_move: float = Field(5, ge=-50, le=50, description="Price move in both contracts")
    front_move: float = Field(4, ge=-50, le=50, description="Extra move in the near contract only")


def run_commodity_curve(p: CommodityCurveInputs) -> Out:
    t = CalcTrace()
    shape = "backwardation" if p.near_price > p.far_price else "contango" if p.near_price < p.far_price else "flat"
    carry = log(p.far_price / p.near_price) / (p.months_between / 12)
    t.add("Annualised slope of the curve", carry, formula=r"\frac{\ln(F_2/F_1)}{T_2-T_1}", inputs={"F1": p.near_price, "F2": p.far_price})
    net = p.near_units + p.far_units
    t.add("Net units: the outright position", net)
    level = net * p.parallel_move
    t.add("P&L from the parallel move", level, formula=r"(Q_1+Q_2)\,dF")
    slope = p.near_units * p.front_move
    t.add("P&L from the extra near-month move", slope, formula=r"Q_1\,dF_{front}")
    t.warn("Futures P&L only; location, grade and storage differences add further basis risk.")
    return {"total_pnl": level + slope, "outright_pnl": level, "curve_pnl": slope, "net_units": net,
            "gross_units": abs(p.near_units) + abs(p.far_units), "curve_shape": shape, "annualised_slope": carry}, t


# ---------------------------------------------------------------- stress testing
SCENARIOS: dict[str, dict[str, float]] = {
    # Hypothetical shocks: basis points for rates and spreads, percent for equity and FX, vol points.
    "rates_up": {"rates_bp": 150, "spread_bp": 50, "equity_pct": -10, "fx_pct": 3, "vol_pts": 5},
    "risk_off": {"rates_bp": -75, "spread_bp": 200, "equity_pct": -25, "fx_pct": -8, "vol_pts": 20},
    "stagflation": {"rates_bp": 200, "spread_bp": 150, "equity_pct": -20, "fx_pct": -5, "vol_pts": 12},
}


class StressInputs(BaseModel):
    scenario: Literal["risk_off", "rates_up", "stagflation"] = Field("risk_off", description="Hypothetical shock set")
    severity: float = Field(1, ge=0.25, le=3, description="Multiplier on every shock")
    dv01: float = Field(-20_000, description="P&L for +1bp in rates")
    cs01: float = Field(-15_000, description="P&L for +1bp in credit spreads")
    equity_delta: float = Field(80_000, description="P&L for +1% in equities")
    equity_gamma: float = Field(-6_000, description="Change in that delta for each further +1%")
    fx_delta: float = Field(50_000, description="P&L for +1% in the foreign currency")
    vega: float = Field(-40_000, description="P&L for +1 volatility point")
    daily_var: float = Field(1_000_000, gt=0, description="Current 1-day 99% VaR, for comparison")
    loss_limit: float = Field(15_000_000, gt=0, description="Stress loss limit, for the reverse test")


def run_stress(p: StressInputs) -> Out:
    t = CalcTrace()
    sh = {k: v * p.severity for k, v in SCENARIOS[p.scenario].items()}
    eq = sh["equity_pct"]
    parts = {"rates_pnl": p.dv01 * sh["rates_bp"], "credit_pnl": p.cs01 * sh["spread_bp"],
             "equity_delta_pnl": p.equity_delta * eq, "equity_gamma_pnl": 0.5 * p.equity_gamma * eq * eq,
             "fx_pnl": p.fx_delta * sh["fx_pct"], "vega_pnl": p.vega * sh["vol_pts"]}
    t.add("Shocks applied", p.scenario, inputs=sh)
    for k, v in parts.items():
        t.add(k.replace("_pnl", "").replace("_", " ") + " P&L", v)
    total = sum(parts.values())
    t.add("Stress P&L", total, formula=r"\sum_i \delta_i x_i+\tfrac12\Gamma x_{eq}^2")
    driver = min(parts, key=lambda k: parts[k]).replace("_pnl", "").replace("_", " ")
    # Reverse stress: smallest multiplier m > 0 with a·m + b·m² = −limit
    b = parts["equity_gamma_pnl"] / p.severity**2
    a = (total - parts["equity_gamma_pnl"]) / p.severity
    roots: list[float] = []
    if abs(b) < 1e-12:
        roots = [-p.loss_limit / a] if a else []
    else:
        disc = a * a - 4 * b * p.loss_limit
        if disc >= 0:
            roots = [(-a - sqrt(disc)) / (2 * b), (-a + sqrt(disc)) / (2 * b)]
    positive = [x for x in roots if x > 0]
    reverse: float | str = min(positive) if positive else "never"
    t.add("Reverse stress: severity that reaches the limit", reverse, formula=r"a\,m+b\,m^2=-L", inputs={"limit": p.loss_limit})
    t.warn("The shock sets are invented for teaching; they are not supervisory or historical scenarios.")
    t.warn("Delta-gamma approximation: at large shocks a full revaluation is needed.")
    return {"stress_pnl": total, "loss_vs_var": -total / p.daily_var, "biggest_loss_driver": driver,
            "severity_reaching_limit": reverse, **parts}, t


# ---------------------------------------------------------------- Monte Carlo
class McOptionInputs(BaseModel):
    n_paths: int = Field(2_000, ge=200, le=20_000, description="Number of simulated days")
    vol: float = Field(0.25, ge=0.05, le=1, description="Annual volatility used to simulate and to price")
    days: int = Field(30, ge=5, le=365, description="Days to expiry of the option")
    delta_hedged: bool = Field(True, description="Hold delta × units of the stock against the sold calls")
    confidence: float = Field(0.99, ge=0.9, le=0.995, description="One-tailed confidence level")
    seed: int = Field(11, ge=1, le=100_000, description="Random seed (reproducible)")


def run_mc_option(p: McOptionInputs) -> Out:
    t = CalcTrace()
    spot, units, rate = 100.0, 100_000, 0.03
    tt, sd = p.days / 365, p.vol / sqrt(252)
    v0 = _call(spot, spot, p.vol, tt, rate)
    delta = _cdf(_d1(spot, spot, p.vol, tt, rate))
    z = lcg_normals(p.seed, p.n_paths)
    s1 = spot * np.exp(sd * z - sd * sd / 2)
    t1 = tt - 1 / 365
    d1 = (np.log(s1 / spot) + (rate + p.vol**2 / 2) * t1) / (p.vol * sqrt(t1))
    v1 = s1 * ndtr(d1) - spot * exp(-rate * t1) * ndtr(d1 - p.vol * sqrt(t1))
    held = delta if p.delta_hedged else 0.0
    pnl = units * (held * (s1 - spot) - (v1 - v0))
    t.add("Simulate the stock one day ahead", f"{p.n_paths} paths", formula=r"S_1=S_0e^{\sigma_d z-\sigma_d^2/2}", inputs={"sigma_d": sd})
    t.add("Reprice the sold calls on every path", f"{units} calls", formula=r"P\&L=N[\Delta(S_1-S_0)-(V_1-V_0)]", inputs={"V0": v0, "delta": held})
    var, es = historical_var(pnl, p.confidence), historical_es(pnl, p.confidence)
    t.add("Monte Carlo VaR", var)
    t.add("Monte Carlo ES", es)
    size = p.n_paths // 10
    batch = [historical_var(pnl[i * size:(i + 1) * size], p.confidence) for i in range(10)]
    mean = sum(batch) / 10
    se = sqrt(sum((x - mean) ** 2 for x in batch) / 9) / sqrt(10)
    t.add("Sampling error of the VaR", se, formula=r"\mathrm{sd}(\mathrm{VaR}_1..\mathrm{VaR}_{10})/\sqrt{10}")
    linear = normal_z(p.confidence) * units * abs(held - delta) * spot * sd
    t.add("Delta-normal VaR", linear, formula=r"z_\alpha N|\Delta_{net}|S\sigma_d")
    t.warn("100,000 at-the-money calls sold on a stock at 100; volatility does not move.")
    counts, edges = np.histogram(pnl, bins=40)
    return {"var": var, "es": es, "sampling_error": se, "relative_error": se / var if var else 0.0, "delta_normal_var": linear,
            "histogram": {"bins": [round(float(e), 2) for e in edges], "counts": [int(c) for c in counts]}}, t


# ---------------------------------------------------------------- Basel 2.5
class Basel25Inputs(BaseModel):
    var_latest: float = Field(8_000_000, ge=0, description="10-day 99% VaR, latest")
    var_avg: float = Field(7_000_000, ge=0, description="10-day 99% VaR, 60-day average")
    svar_latest: float = Field(18_000_000, ge=0, description="Stressed VaR, latest")
    svar_avg: float = Field(17_000_000, ge=0, description="Stressed VaR, 60-day average")
    multiplier: float = Field(3, ge=3, le=4, description="Multiplier on both averages: 3 plus a backtesting add-on up to 1")
    irc: float = Field(15_000_000, ge=0, description="Incremental risk charge")
    crm: float = Field(0, ge=0, description="Comprehensive risk measure (correlation trading)")


def run_basel25(p: Basel25Inputs) -> Out:
    t = CalcTrace()
    v = max(p.var_latest, p.multiplier * p.var_avg)
    s = max(p.svar_latest, p.multiplier * p.svar_avg)
    t.add("VaR charge", v, formula=r"\max\{VaR_{t-1};\,m_c\,VaR_{avg}\}")
    t.add("Stressed VaR charge", s, formula=r"\max\{sVaR_{t-1};\,m_s\,sVaR_{avg}\}")
    total = v + s + p.irc + p.crm
    t.add("Total capital", total, formula=r"\text{VaR}+\text{sVaR}+\text{IRC}+\text{CRM}")
    t.warn("Superseded framework, shown for comparison; one multiplier is used for both VaR and stressed VaR.")
    return {"total_capital": total, "var_charge": v, "svar_charge": s, "added_by_basel_25": s + p.irc + p.crm,
            "multiple_of_old_charge": total / v if v else 0.0, "rwa": 12.5 * total}, t


# ---------------------------------------------------------------- book switch
class BookSwitchInputs(BaseModel):
    banking_before: float = Field(40_000_000, ge=0, description="Banking book capital just before the switch")
    trading_before: float = Field(30_000_000, ge=0, description="Trading book capital just before the switch")
    banking_after: float = Field(45_000_000, ge=0, description="Banking book capital just after the switch")
    trading_after: float = Field(19_000_000, ge=0, description="Trading book capital just after the switch")
    years_to_maturity: float = Field(5, gt=0, le=50, description="Remaining life of the switched positions")
    years_elapsed: float = Field(2, ge=0, le=50, description="Years since the switch")


def run_book_switch(p: BookSwitchInputs) -> Out:
    t = CalcTrace()
    before, after = p.banking_before + p.trading_before, p.banking_after + p.trading_after
    t.add("Total capital before", before, reference="RBC25.15")
    t.add("Total capital after", after, reference="RBC25.15")
    surcharge = max(0.0, before - after)
    t.add("Surcharge on day one", surcharge, formula=r"\max\{0,\,K_{before}-K_{after}\}", reference="RBC25.15")
    left = surcharge * max(0.0, 1 - p.years_elapsed / p.years_to_maturity)
    t.add("Surcharge remaining", left, formula=r"\times(1-t/T)", inputs={"t": p.years_elapsed, "T": p.years_to_maturity})
    t.warn("Straight-line run-off is an assumption; the actual run-off is agreed with the supervisor.")
    return {"surcharge": surcharge, "surcharge_remaining": left, "capital_after_switch": after + surcharge,
            "benefit_allowed": before - (after + surcharge)}, t


# ---------------------------------------------------------------- capital ratios
class CapitalRatioInputs(BaseModel):
    cet1: float = Field(52, ge=0, description="CET1 capital, billions")
    additional_tier1: float = Field(8, ge=0, description="Additional Tier 1, billions")
    tier2: float = Field(10, ge=0, description="Tier 2, billions")
    credit_rwa: float = Field(280, ge=0, description="Credit RWA under the bank's own approaches, billions")
    market_capital: float = Field(4, ge=0, description="Market risk capital requirement, billions")
    operational_rwa: float = Field(60, ge=0, description="Operational RWA, billions")
    credit_rwa_sa: float = Field(480, ge=0, description="Credit RWA, standardised approach, billions")
    market_capital_sa: float = Field(5.6, ge=0, description="Market risk capital, standardised approach, billions")


def run_capital_ratio(p: CapitalRatioInputs) -> Out:
    t = CalcTrace()
    market = 12.5 * p.market_capital
    t.add("Market RWA", market, formula=r"12.5\times K_{market}")
    pre = p.credit_rwa + market + p.operational_rwa
    t.add("RWA before the floor", pre, inputs={"credit": p.credit_rwa, "market": market, "operational": p.operational_rwa}, reference="RBC20.4")
    base = p.credit_rwa_sa + 12.5 * p.market_capital_sa + p.operational_rwa
    floor = 0.725 * base
    t.add("Output floor", floor, formula=r"72.5\%\times RWA_{SA}", inputs={"base": base}, reference="RBC20.4")
    rwa = max(pre, floor)
    t.add("RWA used in the ratios", rwa, formula=r"\max\{RWA;\,floor\}", reference="RBC20.4")
    t1 = p.cet1 + p.additional_tier1
    r = [x / rwa if rwa else 0.0 for x in (p.cet1, t1, t1 + p.tier2)]
    meets = r[0] >= 0.045 and r[1] >= 0.06 and r[2] >= 0.08
    t.add("Minimums of 4.5%, 6% and 8% met", "yes" if meets else "no", inputs={"CET1": r[0], "T1": r[1], "Total": r[2]}, reference="RBC20.1")
    t.warn("Full 72.5% floor without the phase-in; buffers other than the 2.5% conservation buffer are left out.")
    return {"rwa": rwa, "floor_binds": floor > pre, "cet1_ratio": r[0], "tier1_ratio": r[1], "total_ratio": r[2],
            "cet1_above_7pct": p.cet1 - 0.07 * rwa, "market_share_of_rwa": market / pre if pre else 0.0, "meets_minimums": meets}, t
