"""Input models and run functions for the FRTB calculations (registered in ``registry.py``)."""
from __future__ import annotations

from math import sqrt
from typing import Any, Literal

from pydantic import BaseModel, Field

from risklab_engine.core.trace import CalcTrace
from risklab_engine.frtb import rules as r

Rating = Literal["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "Unrated", "Defaulted"]
Seniority = Literal["covered_bond", "senior", "non_senior", "equity"]
Out = tuple[dict[str, Any], CalcTrace]


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


# ---------------------------------------------------------------- SBM: GIRR delta
class SbmGirrInputs(BaseModel):
    usd_2y: float = Field(25_000, description="USD 2-year PV01 (gain for a 1bp move, in reporting currency)")
    usd_5y: float = Field(0, description="USD 5-year PV01")
    usd_10y: float = Field(-20_000, description="USD 10-year PV01")
    usd_30y: float = Field(0, description="USD 30-year PV01")
    eur_5y: float = Field(0, description="EUR 5-year PV01")
    eur_10y: float = Field(10_000, description="EUR 10-year PV01")
    reduced_weights: bool = Field(True, description="Divide risk weights by √2 (MAR21.44, specified currencies)")


def run_sbm_girr(p: SbmGirrInputs) -> Out:
    t = CalcTrace()
    book = {"USD": {2.0: p.usd_2y, 5.0: p.usd_5y, 10.0: p.usd_10y, 30.0: p.usd_30y},
            "EUR": {5.0: p.eur_5y, 10.0: p.eur_10y}}
    ws = {ccy: {tn: pv01 / 0.0001 * r.girr_risk_weight(tn, p.reduced_weights) for tn, pv01 in s.items()}
          for ccy, s in book.items()}
    for ccy, s in ws.items():
        t.add(f"{ccy} bucket: net weighted sensitivity S_b", sum(s.values()),
              formula=r"S_b=\sum_k RW_k\,s_k,\quad s_k=PV01_k/0.0001",
              inputs={f"WS_{tn:g}y": v for tn, v in s.items()}, reference="MAR21.4")
    out: dict[str, float] = {}
    for sc in ("low", "medium", "high"):
        k = {ccy: r.sbm_bucket(s, sc) for ccy, s in ws.items()}
        out[sc] = r.sbm_across([(k[c], sum(ws[c].values())) for c in ws], sc)
        t.add(f"Delta capital, {sc} correlations", out[sc],
              formula=r"\sqrt{\sum_b K_b^2+\sum_b\sum_{c\ne b}\gamma_{bc}S_bS_c}",
              inputs={"K_USD": k["USD"], "K_EUR": k["EUR"],
                      "gamma": r.scenario_correlation(r.MAR21["cross_bucket_gamma"], sc)}, reference="MAR21.6")
    capital = max(out.values())
    binding = max(out, key=lambda s: out[s])
    gross = sum(abs(v) for s in ws.values() for v in s.values())
    t.add("Capital = largest scenario", capital, formula=r"\max(\text{low},\text{medium},\text{high})", reference="MAR21.7")
    t.warn("GIRR delta only: one curve per currency, no vega, curvature, inflation or cross-currency basis.")
    t.warn("The binding correlation scenario is chosen for the whole SBM portfolio; with one risk class that is this number.")
    return {"capital": capital, "binding_scenario": binding, "low": out["low"], "medium": out["medium"],
            "high": out["high"], "gross_weighted": gross, "diversification": 1 - capital / gross if gross else 0.0}, t


# ---------------------------------------------------------------- DRC, non-securitisations
class DrcInputs(BaseModel):
    long_notional: float = Field(10_000_000, ge=0, description="Long face value (loses if the issuer defaults)")
    long_price: float = Field(0.95, ge=0, le=2, description="Long market value as a fraction of par")
    long_seniority: Seniority = Field("senior", description="Sets LGD: covered 25%, senior 75%, non-senior and equity 100%")
    long_rating: Rating = Field("BB", description="Long issuer rating")
    long_maturity: float = Field(5, gt=0, le=30, description="Long maturity in years")
    short_notional: float = Field(6_000_000, ge=0, description="Short face value (gains if the issuer defaults)")
    short_price: float = Field(1.0, ge=0, le=2, description="Short market value as a fraction of par")
    short_seniority: Seniority = Field("senior", description="Short seniority")
    short_rating: Rating = Field("BBB", description="Short issuer rating (ignored when it is the same issuer)")
    short_maturity: float = Field(5, gt=0, le=30, description="Short maturity in years")
    same_issuer: bool = Field(False, description="Both legs reference the same obligor")


def run_drc(p: DrcInputs) -> Out:
    t = CalcTrace()
    legs = {}
    for name, n, px, sen, mat, is_long in (
            ("long", p.long_notional, p.long_price, p.long_seniority, p.long_maturity, True),
            ("short", p.short_notional, p.short_price, p.short_seniority, p.short_maturity, False)):
        gross = r.gross_jtd(n, px, sen, is_long)
        t.add(f"Gross JTD, {name}", gross,
              formula=(r"\max(LGD\times N+P\&L,0)" if is_long else r"\min(LGD\times N+P\&L,0)"),
              inputs={"LGD": r.MAR22["lgd"][sen], "N": n if is_long else -n, "price": px}, reference="MAR22.11")
        w = r.maturity_weight(mat)
        legs[name] = gross * w
        t.add(f"Maturity-weighted JTD, {name}", legs[name], formula=r"JTD\times\min(\max(M,0.25),1)",
              inputs={"weight": w}, reference="MAR22.15")
    net_long, net_short = legs["long"], -legs["short"]
    rw_long = r.MAR22["risk_weights"][p.long_rating]
    rw_short = rw_long if p.same_issuer else r.MAR22["risk_weights"][p.short_rating]
    offset = p.same_issuer and r.can_offset(p.long_seniority, p.short_seniority)
    if offset:
        net = legs["long"] + legs["short"]
        net_long, net_short = max(net, 0.0), max(-net, 0.0)
        t.add("Same obligor, short not senior to long: full offset", net, reference="MAR22.19")
    elif p.same_issuer:
        t.warn("Same obligor, but the short is senior to the long, so MAR22.19 does not allow offsetting.")
    total = net_long + net_short
    hbr = net_long / total if total else 0.0
    t.add("Hedge benefit ratio", hbr, formula=r"HBR=\frac{\sum netJTD_{long}}{\sum netJTD_{long}+\sum|netJTD_{short}|}",
          inputs={"net_long": net_long, "net_short": net_short}, reference="MAR22.23")
    drc = max(rw_long * net_long - hbr * rw_short * net_short, 0.0)
    t.add("Bucket DRC", drc, formula=r"\max\left[\sum RW\,netJTD_{long}-HBR\sum RW\,|netJTD_{short}|,\,0\right]",
          inputs={"RW_long": rw_long, "RW_short": rw_short}, reference="MAR22.25")
    unhedged = rw_long * legs["long"]
    t.warn("One bucket and one position per side; securitisations and the correlation trading portfolio are not covered.")
    return {"drc": drc, "hedge_benefit_ratio": hbr, "net_long_jtd": net_long, "net_short_jtd": net_short,
            "offset_applied": bool(offset), "drc_without_short": unhedged,
            "hedge_saving": 1 - drc / unhedged if unhedged else 0.0}, t


# ---------------------------------------------------------------- RFET
class RfetInputs(BaseModel):
    observations: int = Field(40, ge=1, le=365, description="Real price observations in the past 12 months")
    gap_start: int = Field(150, ge=0, le=365, description="Day on which a period with no observations begins")
    gap_days: int = Field(60, ge=0, le=180, description="Length of that period in days")


def run_rfet(p: RfetInputs) -> Out:
    t = CalcTrace()
    m = r.MAR31
    days = r.observation_days(p.observations, p.gap_start, p.gap_days)
    t.add("Countable observations (one per day at most)", len(days), inputs={"reported": p.observations}, reference="MAR31.13")
    worst = r.min_in_window(days)
    t.add("Fewest observations in any 90-day period", worst, formula=r"\min_s \#\{d: s\le d<s+90\}", reference="MAR31.13")
    c1 = len(days) >= m["min_observations"] and worst >= m["min_per_window"]
    c2 = len(days) >= m["alternative_min_observations"]
    t.add("Criterion 1: at least 24, and at least 4 in every 90 days", _yes(c1), reference="MAR31.13")
    t.add("Criterion 2: at least 100", _yes(c2), reference="MAR31.13")
    t.warn("Observations are spread evenly outside the gap; a bank tests actual trade and quote dates.")
    t.warn("Passing is necessary, not sufficient: the data must also meet the MAR31.26 principles.")
    return {"passes_rfet": c1 or c2, "treatment": "modellable candidate (ES)" if c1 or c2 else "NMRF (SES)",
            "countable_observations": len(days), "worst_90_day_count": worst,
            "criterion_1": c1, "criterion_2": c2}, t


# ---------------------------------------------------------------- Backtesting
class BacktestInputs(BaseModel):
    actual_exceptions: int = Field(6, ge=0, le=50, description="Bank-wide days with actual loss above 99% VaR (250 days)")
    hypothetical_exceptions: int = Field(4, ge=0, le=50, description="Bank-wide days with hypothetical loss above 99% VaR")
    true_coverage: float = Field(0.98, ge=0.95, le=0.995, description="What-if: the coverage your '99%' VaR really delivers")
    desk_exceptions_99: int = Field(9, ge=0, le=50, description="One desk: exceptions at the 99th percentile")
    desk_exceptions_975: int = Field(14, ge=0, le=80, description="One desk: exceptions at the 97.5th percentile")


def run_backtest(p: BacktestInputs) -> Out:
    t = CalcTrace()
    n = r.MAR32["observations"]
    k = max(p.actual_exceptions, p.hypothetical_exceptions)
    t.add("Governing exception count", k, formula=r"\max(\text{APL count},\text{HPL count})",
          inputs={"APL": p.actual_exceptions, "HPL": p.hypothetical_exceptions}, reference="MAR32.5")
    zone, mult = r.backtest_zone(k)
    t.add(f"Zone: {zone}; multiplier", mult, reference="MAR32.9")
    p_good = r.binomial_tail(k, n, 0.01)
    t.add("Chance of this many or more if the model is right", p_good,
          formula=r"P(X\ge k),\;X\sim\mathrm{Bin}(250,\,0.01)", inputs={"k": k})
    false_alarm = r.binomial_tail(r.MAR32["amber_from"], n, 0.01)
    missed = 1 - r.binomial_tail(r.MAR32["amber_from"], n, 1 - p.true_coverage)
    t.add("Chance a model with the what-if coverage still shows green", missed,
          formula=r"P(X\le 4),\;X\sim\mathrm{Bin}(250,\,1-c)", inputs={"c": p.true_coverage})
    desk_ok = (p.desk_exceptions_99 <= r.MAR32["desk_max_exceptions_99"]
               and p.desk_exceptions_975 <= r.MAR32["desk_max_exceptions_975"])
    t.add("Desk stays eligible for the IMA on backtesting", _yes(desk_ok),
          inputs={"limit_99": 12, "limit_97.5": 30}, reference="MAR32.19")
    t.warn("Probabilities assume independent exceptions; in practice they cluster in volatile periods.")
    return {"zone": zone, "multiplier": mult, "governing_exceptions": k, "prob_if_model_right": p_good,
            "false_alarm_rate": false_alarm, "bad_model_stays_green": missed, "desk_passes": desk_ok}, t


# ---------------------------------------------------------------- PLA
class PlaInputs(BaseModel):
    unexplained: float = Field(0.3, ge=0, le=2, description="Noise in RTPL relative to HPL volatility (missing risk factors)")
    vol_ratio: float = Field(1.0, ge=0.4, le=1.8, description="RTPL volatility / HPL volatility (mis-scaled risk)")
    bias: float = Field(0.0, ge=-1, le=1, description="Constant RTPL shift, in HPL standard deviations")
    seed: int = Field(7, ge=1, le=100_000, description="Random seed (reproducible)")


def run_pla(p: PlaInputs) -> Out:
    t = CalcTrace()
    n = r.MAR32["observations"]
    z = r.lcg_normals(p.seed, 2 * n)
    hpl, eps = z[:n], z[n:]
    rtpl = p.vol_ratio * (hpl + p.unexplained * eps) / sqrt(1 + p.unexplained**2) + p.bias
    t.add("Simulate paired daily HPL and RTPL", f"{n} days",
          formula=r"RTPL=v\,\frac{HPL+u\,\varepsilon}{\sqrt{1+u^2}}+b", inputs={"u": p.unexplained, "v": p.vol_ratio, "b": p.bias})
    rho = r.spearman(hpl, rtpl)
    t.add("Spearman correlation of ranks", rho, formula=r"\rho_S=\mathrm{corr}(R_{HPL},R_{RTPL})", reference="MAR32.38")
    ks = r.ks_distance(hpl, rtpl)
    t.add("Kolmogorov-Smirnov distance", ks, formula=r"\max_x|F_{HPL}(x)-F_{RTPL}(x)|", reference="MAR32.41")
    zone = r.pla_zone(rho, ks)
    t.add("PLA zone", zone, reference="MAR32.42")
    t.warn("Synthetic normal P&L; a bank uses the desk's own 250-day HPL and RTPL series.")
    effect = {"green": "IMA, no surcharge", "amber": "IMA with capital surcharge", "red": "standardised approach"}[zone]
    return {"zone": zone, "consequence": effect, "spearman": rho, "ks": ks}, t


# ---------------------------------------------------------------- IMA capital
class ImaCapitalInputs(BaseModel):
    imcc_latest: float = Field(40_000_000, ge=0, description="IMCC, most recent day")
    ses_latest: float = Field(10_000_000, ge=0, description="SES (non-modellable factors), most recent day")
    imcc_avg: float = Field(36_000_000, ge=0, description="IMCC, 60-day average")
    ses_avg: float = Field(9_000_000, ge=0, description="SES, 60-day average")
    exceptions: int = Field(6, ge=0, le=30, description="Bank-wide backtesting exceptions in 250 days")
    drc_latest: float = Field(12_000_000, ge=0, description="Internal-model DRC, most recent")
    drc_avg: float = Field(14_000_000, ge=0, description="Internal-model DRC, 12-week average")
    sa_green: float = Field(80_000_000, ge=0, description="Standardised capital of approved desks in the PLA green zone")
    sa_amber: float = Field(40_000_000, ge=0, description="Standardised capital of approved desks in the PLA amber zone")
    sa_ineligible: float = Field(25_000_000, ge=0, description="C_U: standardised capital of desks outside the IMA")


def run_ima_capital(p: ImaCapitalInputs) -> Out:
    t = CalcTrace()
    zone, mc = r.backtest_zone(p.exceptions)
    t.add("Multiplier m_c (1.5 plus backtesting add-on)", mc, inputs={"exceptions": p.exceptions}, reference="MAR33.42")
    spot, avg = p.imcc_latest + p.ses_latest, mc * p.imcc_avg + p.ses_avg
    ca = max(spot, avg)
    t.add("C_A, approved desks before default risk", ca,
          formula=r"\max\{IMCC_{t-1}+SES_{t-1};\;m_c\,IMCC_{avg}+SES_{avg}\}",
          inputs={"latest": spot, "average": avg}, reference="MAR33.41")
    drc = float(max(p.drc_latest, p.drc_avg))
    t.add("DRC, greater of latest and 12-week average", drc, reference="MAR33.22")
    ima = ca + drc
    sa_ga = p.sa_green + p.sa_amber
    k = r.MAR33["surcharge_factor"] * p.sa_amber / sa_ga if sa_ga else 0.0
    t.add("k", k, formula=r"k=0.5\times\frac{\sum_{i\in A}SA_i}{\sum_{i\in G,A}SA_i}", reference="MAR33.45")
    surcharge = k * max(0.0, sa_ga - ima)
    t.add("PLA amber surcharge", surcharge, formula=r"k\cdot\max\{0,\,SA_{G,A}-IMA_{G,A}\}",
          inputs={"SA_G,A": sa_ga, "IMA_G,A": ima}, reference="MAR33.45")
    sa_all = sa_ga + p.sa_ineligible
    acr = min(ima + surcharge + p.sa_ineligible, sa_all) + max(0.0, ima - sa_ga)
    t.add("Total market risk capital", acr,
          formula=r"\min\{IMA_{G,A}+\text{surcharge}+C_U;\;SA_{all}\}+\max\{0;\,IMA_{G,A}-SA_{G,A}\}",
          inputs={"C_U": p.sa_ineligible, "SA_all": sa_all}, reference="MAR33.43")
    rwa = acr * r.MAR33["rwa_multiplier"]
    t.add("Risk-weighted assets", rwa, formula=r"12.5\times ACR", reference="MAR33.46")
    t.warn("SA for all desks is taken as the sum of the three SA inputs; a real SA run would diversify across desks.")
    return {"total_capital": acr, "rwa": rwa, "multiplier": mc, "backtesting_zone": zone, "c_a": ca, "drc": drc,
            "surcharge": surcharge, "sa_all_desks": sa_all, "saving_vs_sa": 1 - acr / sa_all if sa_all else 0.0}, t
