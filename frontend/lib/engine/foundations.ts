/**
 * TypeScript port of backend/risklab_engine/calcs/foundations.py.
 * Python is the reference; scripts/parity.ts checks every output field against it.
 */
import { historicalEs, historicalVar } from "./calcs";
import { lcgNormals } from "./frtb";
import { histogram, normCdf, normPdf, normPpf } from "./math";
import { Trace } from "./trace";

type Inputs = Record<string, unknown>;
type Runner = (p: Inputs) => { result: Record<string, unknown>; trace: Trace };

const num = (p: Inputs, k: string) => Number(p[k]);
const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0);

const d1Of = (s: number, k: number, vol: number, t: number, r: number) => (Math.log(s / k) + (r + (vol * vol) / 2) * t) / (vol * Math.sqrt(t));
function call(s: number, k: number, vol: number, t: number, r: number): number {
  if (t <= 0) return Math.max(s - k, 0);
  const d1 = d1Of(s, k, vol, t, r);
  return s * normCdf(d1) - k * Math.exp(-r * t) * normCdf(d1 - vol * Math.sqrt(t));
}

function bond(face: number, coupon: number, y: number, years: number): number {
  const c = (face * coupon) / 2, df = 1 / (1 + y / 2);
  let pv = face * Math.pow(df, 2 * years);
  for (let k = 1; k <= 2 * years; k++) pv += c * Math.pow(df, k);
  return pv;
}

// Hypothetical shocks: basis points for rates and spreads, percent for equity and FX, vol points.
const SCENARIOS: Record<string, Record<string, number>> = {
  rates_up: { rates_bp: 150, spread_bp: 50, equity_pct: -10, fx_pct: 3, vol_pts: 5 },
  risk_off: { rates_bp: -75, spread_bp: 200, equity_pct: -25, fx_pct: -8, vol_pts: 20 },
  stagflation: { rates_bp: 200, spread_bp: 150, equity_pct: -20, fx_pct: -5, vol_pts: 12 },
};

export const foundationRunners: Record<string, Runner> = {
  factor_var(p) {
    const t = new Trace(), c = num(p, "confidence"), z = normPpf(c);
    const s = [num(p, "rates_risk"), num(p, "equity_risk"), num(p, "fx_risk")];
    t.add("Normal quantile", z, { formula: "z_\\alpha=\\Phi^{-1}(\\alpha)", inputs: { alpha: c } });
    const alone = s.map((x) => z * x), all = sum(alone);
    t.add("Sum of standalone VaRs", all, { formula: "\\sum_i z_\\alpha\\sigma_i", inputs: { rates: alone[0], equity: alone[1], fx: alone[2] } });
    const total = (rho: number) => z * Math.sqrt(Math.max(0, sum(s.map((x) => x * x)) + rho * 2 * (s[0] * s[1] + s[0] * s[2] + s[1] * s[2])));
    const rho = num(p, "correlation"), rhoS = num(p, "stress_correlation"), normal = total(rho), stressed = total(rhoS);
    t.add("Portfolio VaR, normal correlation", normal, { formula: "z_\\alpha\\sqrt{\\sum_i\\sigma_i^2+\\rho\\sum_{i\\ne j}\\sigma_i\\sigma_j}", inputs: { rho } });
    t.add("Portfolio VaR, stressed correlation", stressed, { inputs: { rho: rhoS } });
    t.warn("Normal P&L and one common correlation; real books have a full correlation matrix and fatter tails.");
    return { result: { portfolio_var: normal, stressed_correlation_var: stressed, sum_of_standalone: all, diversification_benefit: all ? 1 - normal / all : 0, benefit_under_stress: all ? 1 - stressed / all : 0 }, trace: t };
  },

  option_explain(p) {
    const t = new Trace(), r = 0.03;
    const S = num(p, "spot"), K = num(p, "strike"), vol = num(p, "vol"), N = num(p, "contracts"), dv = num(p, "vol_move");
    const tt = num(p, "days") / 365, dt = num(p, "days_passed") / 365, dS = S * num(p, "spot_move");
    const v0 = call(S, K, vol, tt, r), v1 = call(S + dS, K, vol + dv, tt - dt, r), actual = N * (v1 - v0);
    t.add("Full revaluation P&L", actual, { formula: "N\\,[V(S+dS,\\sigma+d\\sigma,t+dt)-V(S,\\sigma,t)]", inputs: { before: v0, after: v1 } });
    const d1 = d1Of(S, K, vol, tt, r), d2 = d1 - vol * Math.sqrt(tt), q = Math.sqrt(tt);
    const delta = normCdf(d1), gamma = normPdf(d1) / (S * vol * q), vega = S * normPdf(d1) * q;
    const theta = (-S * normPdf(d1) * vol) / (2 * q) - r * K * Math.exp(-r * tt) * normCdf(d2);
    const parts = { delta_pnl: N * delta * dS, gamma_pnl: (N * gamma * dS * dS) / 2, vega_pnl: N * vega * dv, theta_pnl: N * theta * dt };
    t.add("Delta", parts.delta_pnl, { formula: "N\\,\\Delta\\,dS", inputs: { delta, dS } });
    t.add("Gamma", parts.gamma_pnl, { formula: "\\tfrac12 N\\,\\Gamma\\,dS^2", inputs: { gamma } });
    t.add("Vega", parts.vega_pnl, { formula: "N\\,\\mathcal V\\,d\\sigma", inputs: { vega } });
    t.add("Theta", parts.theta_pnl, { formula: "N\\,\\Theta\\,dt", inputs: { theta } });
    const explained = sum(Object.values(parts));
    t.add("Unexplained", actual - explained, { formula: "\\text{actual}-\\text{explained}" });
    t.warn("European call under Black-Scholes with a 3% rate and no dividends.");
    return { result: { actual_pnl: actual, ...parts, explained_pnl: explained, unexplained_pnl: actual - explained }, trace: t };
  },

  bond_rate_risk(p) {
    const t = new Trace(), face = num(p, "face"), cpn = num(p, "coupon"), y = num(p, "yield_rate"), T = num(p, "maturity"), bp = num(p, "shock_bp");
    const price = bond(face, cpn, y, T), c = (face * cpn) / 2, df = 1 / (1 + y / 2), n = 2 * T;
    t.add("Price today", price, { formula: "P=\\sum_k \\frac{c/2}{(1+y/2)^k}+\\frac{F}{(1+y/2)^{2T}}", inputs: { y } });
    let a = 0, b = 0;
    for (let k = 1; k <= n; k++) {
      const pv = (c + (k === n ? face : 0)) * Math.pow(df, k);
      a += (k / 2) * pv; b += ((k * (k + 1)) / 4) * pv;
    }
    const dur = price ? (a * df) / price : 0, conv = price ? (b * df * df) / price : 0;
    t.add("Modified duration", dur, { formula: "D=-\\frac1P\\frac{dP}{dy}" });
    t.add("Convexity", conv, { formula: "C=\\frac1P\\frac{d^2P}{dy^2}" });
    const dv01 = dur * price * 0.0001, dy = bp / 10000;
    t.add("DV01: loss for one basis point", dv01, { formula: "D\\,P\\times0.0001" });
    const actual = bond(face, cpn, y + dy, T) - price, linear = -dur * price * dy, curved = linear + 0.5 * conv * price * dy * dy;
    t.add("P&L by full repricing", actual, { inputs: { dy } });
    t.add("P&L by duration alone", linear, { formula: "-D\\,P\\,dy" });
    t.add("P&L by duration and convexity", curved, { formula: "-D\\,P\\,dy+\\tfrac12 C\\,P\\,dy^2" });
    t.warn("Parallel yield move; a curve that changes shape needs one sensitivity per tenor.");
    return { result: { price, modified_duration: dur, convexity: conv, dv01, actual_pnl: actual, duration_pnl: linear, duration_convexity_pnl: curved }, trace: t };
  },

  credit_bond(p) {
    const t = new Trace(), face = num(p, "face"), cpn = num(p, "coupon"), T = num(p, "maturity"), r = num(p, "risk_free"), s = num(p, "spread_bp") / 10000, R = num(p, "recovery"), bp = num(p, "spread_shock_bp");
    const y = r + s, price = bond(face, cpn, y, T);
    t.add("Price", price, { formula: "y=r+s", inputs: { r, s } });
    const cs01 = price - bond(face, cpn, y + 0.0001, T);
    t.add("CS01: loss if the spread widens 1bp", cs01, { formula: "P(s)-P(s+0.0001)" });
    const shock = bond(face, cpn, y + bp / 10000, T) - price;
    t.add("P&L of the spread move", shock, { inputs: { shock_bp: bp } });
    const h = s / (1 - R), pd1 = 1 - Math.exp(-h), pdT = 1 - Math.exp(-h * T), jtd = R * face - price;
    t.add("Default intensity implied by the spread", h, { formula: "\\lambda\\approx\\frac{s}{1-R}", inputs: { R } });
    t.add("Implied chance of default before maturity", pdT, { formula: "1-e^{-\\lambda T}", inputs: { T } });
    t.add("P&L if the issuer defaults today", jtd, { formula: "R\\,F-P" });
    t.warn("Implied default probabilities are risk-neutral: they include a risk premium and overstate observed default rates.");
    return { result: { price, cs01, spread_pnl: shock, jump_to_default_pnl: jtd, implied_pd_1y: pd1, implied_pd_to_maturity: pdT }, trace: t };
  },

  equity_hedge(p) {
    const t = new Trace(), z = normPpf(num(p, "confidence")), V = num(p, "position"), beta = num(p, "beta"), h = num(p, "hedge"), sm = num(p, "market_vol");
    const exposure = V * beta, futures = 0 - h * exposure;
    t.add("Beta-weighted exposure", exposure, { formula: "\\beta V", inputs: { beta } });
    t.add("Index futures", futures, { formula: "-h\\,\\beta V", inputs: { h } });
    const market = z * Math.abs(exposure + futures) * sm, specific = z * V * num(p, "specific_vol");
    t.add("Market VaR after the hedge", market, { formula: "z_\\alpha\\,|1-h|\\,|\\beta| V\\sigma_m" });
    t.add("Stock-specific VaR", specific, { formula: "z_\\alpha V\\sigma_\\varepsilon" });
    const total = Math.sqrt(market ** 2 + specific ** 2), before = Math.sqrt((z * exposure * sm) ** 2 + specific ** 2);
    t.add("Total VaR", total, { formula: "\\sqrt{\\mathrm{VaR}_m^2+\\mathrm{VaR}_\\varepsilon^2}" });
    t.warn("One-factor model with stable beta; betas drift and rise together in sell-offs.");
    return { result: { total_var: total, unhedged_var: before, market_var: market, specific_var: specific, futures_notional: futures, var_reduction: before ? 1 - total / before : 0 }, trace: t };
  },

  commodity_curve(p) {
    const t = new Trace(), F1 = num(p, "near_price"), F2 = num(p, "far_price"), Q1 = num(p, "near_units"), Q2 = num(p, "far_units");
    const shape = F1 > F2 ? "backwardation" : F1 < F2 ? "contango" : "flat", carry = Math.log(F2 / F1) / (num(p, "months_between") / 12);
    t.add("Annualised slope of the curve", carry, { formula: "\\frac{\\ln(F_2/F_1)}{T_2-T_1}", inputs: { F1, F2 } });
    const net = Q1 + Q2, level = net * num(p, "parallel_move"), slope = Q1 * num(p, "front_move");
    t.add("Net units: the outright position", net);
    t.add("P&L from the parallel move", level, { formula: "(Q_1+Q_2)\\,dF" });
    t.add("P&L from the extra near-month move", slope, { formula: "Q_1\\,dF_{front}" });
    t.warn("Futures P&L only; location, grade and storage differences add further basis risk.");
    return { result: { total_pnl: level + slope, outright_pnl: level, curve_pnl: slope, net_units: net, gross_units: Math.abs(Q1) + Math.abs(Q2), curve_shape: shape, annualised_slope: carry }, trace: t };
  },

  stress_scenario(p) {
    const t = new Trace(), name = String(p.scenario), m = num(p, "severity"), L = num(p, "loss_limit");
    const sh = Object.fromEntries(Object.entries(SCENARIOS[name]).map(([k, v]) => [k, v * m])), eq = sh.equity_pct;
    const parts: Record<string, number> = {
      rates_pnl: num(p, "dv01") * sh.rates_bp, credit_pnl: num(p, "cs01") * sh.spread_bp, equity_delta_pnl: num(p, "equity_delta") * eq,
      equity_gamma_pnl: 0.5 * num(p, "equity_gamma") * eq * eq, fx_pnl: num(p, "fx_delta") * sh.fx_pct, vega_pnl: num(p, "vega") * sh.vol_pts,
    };
    const label = (k: string) => k.replace("_pnl", "").replace(/_/g, " ");
    t.add("Shocks applied", name, { inputs: sh });
    for (const [k, v] of Object.entries(parts)) t.add(`${label(k)} P&L`, v);
    const total = sum(Object.values(parts));
    t.add("Stress P&L", total, { formula: "\\sum_i \\delta_i x_i+\\tfrac12\\Gamma x_{eq}^2" });
    const driver = label(Object.keys(parts).reduce((w, k) => (parts[k] < parts[w] ? k : w)));
    // Reverse stress: smallest multiplier m > 0 with a·m + b·m² = −limit
    const b = parts.equity_gamma_pnl / m ** 2, a = (total - parts.equity_gamma_pnl) / m;
    let roots: number[] = [];
    if (Math.abs(b) < 1e-12) roots = a ? [-L / a] : [];
    else {
      const disc = a * a - 4 * b * L;
      if (disc >= 0) roots = [(-a - Math.sqrt(disc)) / (2 * b), (-a + Math.sqrt(disc)) / (2 * b)];
    }
    const positive = roots.filter((x) => x > 0), reverse = positive.length ? Math.min(...positive) : "never";
    t.add("Reverse stress: severity that reaches the limit", reverse, { formula: "a\\,m+b\\,m^2=-L", inputs: { limit: L } });
    t.warn("The shock sets are invented for teaching; they are not supervisory or historical scenarios.");
    t.warn("Delta-gamma approximation: at large shocks a full revaluation is needed.");
    return { result: { stress_pnl: total, loss_vs_var: -total / num(p, "daily_var"), biggest_loss_driver: driver, severity_reaching_limit: reverse, ...parts }, trace: t };
  },

  mc_option_var(p) {
    const t = new Trace(), S = 100, N = 100000, r = 0.03, n = num(p, "n_paths"), vol = num(p, "vol"), c = num(p, "confidence");
    const tt = num(p, "days") / 365, sd = vol / Math.sqrt(252), v0 = call(S, S, vol, tt, r), delta = normCdf(d1Of(S, S, vol, tt, r));
    const held = p.delta_hedged === true || p.delta_hedged === "true" ? delta : 0, t1 = tt - 1 / 365;
    const pnl = lcgNormals(num(p, "seed"), n).map((z) => {
      const s1 = S * Math.exp(sd * z - (sd * sd) / 2);
      return N * (held * (s1 - S) - (call(s1, S, vol, t1, r) - v0));
    });
    t.add("Simulate the stock one day ahead", `${n} paths`, { formula: "S_1=S_0e^{\\sigma_d z-\\sigma_d^2/2}", inputs: { sigma_d: sd } });
    t.add("Reprice the sold calls on every path", `${N} calls`, { formula: "P\\&L=N[\\Delta(S_1-S_0)-(V_1-V_0)]", inputs: { V0: v0, delta: held } });
    const v = historicalVar(pnl, c), es = historicalEs(pnl, c), size = Math.floor(n / 10);
    t.add("Monte Carlo VaR", v);
    t.add("Monte Carlo ES", es);
    const batch = Array.from({ length: 10 }, (_, i) => historicalVar(pnl.slice(i * size, (i + 1) * size), c)), mean = sum(batch) / 10;
    const se = Math.sqrt(sum(batch.map((x) => (x - mean) ** 2)) / 9) / Math.sqrt(10);
    t.add("Sampling error of the VaR", se, { formula: "\\mathrm{sd}(\\mathrm{VaR}_1..\\mathrm{VaR}_{10})/\\sqrt{10}" });
    const linear = normPpf(c) * N * Math.abs(held - delta) * S * sd;
    t.add("Delta-normal VaR", linear, { formula: "z_\\alpha N|\\Delta_{net}|S\\sigma_d" });
    t.warn("100,000 at-the-money calls sold on a stock at 100; volatility does not move.");
    return { result: { var: v, es, sampling_error: se, relative_error: v ? se / v : 0, delta_normal_var: linear, histogram: histogram(pnl) }, trace: t };
  },

  basel25_capital(p) {
    const t = new Trace(), m = num(p, "multiplier"), irc = num(p, "irc"), crm = num(p, "crm");
    const v = Math.max(num(p, "var_latest"), m * num(p, "var_avg")), s = Math.max(num(p, "svar_latest"), m * num(p, "svar_avg"));
    t.add("VaR charge", v, { formula: "\\max\\{VaR_{t-1};\\,m_c\\,VaR_{avg}\\}" });
    t.add("Stressed VaR charge", s, { formula: "\\max\\{sVaR_{t-1};\\,m_s\\,sVaR_{avg}\\}" });
    const total = v + s + irc + crm;
    t.add("Total capital", total, { formula: "\\text{VaR}+\\text{sVaR}+\\text{IRC}+\\text{CRM}" });
    t.warn("Superseded framework, shown for comparison; one multiplier is used for both VaR and stressed VaR.");
    return { result: { total_capital: total, var_charge: v, svar_charge: s, added_by_basel_25: s + irc + crm, multiple_of_old_charge: v ? total / v : 0, rwa: 12.5 * total }, trace: t };
  },

  book_switch(p) {
    const t = new Trace(), before = num(p, "banking_before") + num(p, "trading_before"), after = num(p, "banking_after") + num(p, "trading_after");
    t.add("Total capital before", before, { reference: "RBC25.15" });
    t.add("Total capital after", after, { reference: "RBC25.15" });
    const surcharge = Math.max(0, before - after), el = num(p, "years_elapsed"), T = num(p, "years_to_maturity");
    t.add("Surcharge on day one", surcharge, { formula: "\\max\\{0,\\,K_{before}-K_{after}\\}", reference: "RBC25.15" });
    const left = surcharge * Math.max(0, 1 - el / T);
    t.add("Surcharge remaining", left, { formula: "\\times(1-t/T)", inputs: { t: el, T } });
    t.warn("Straight-line run-off is an assumption; the actual run-off is agreed with the supervisor.");
    return { result: { surcharge, surcharge_remaining: left, capital_after_switch: after + surcharge, benefit_allowed: before - (after + surcharge) }, trace: t };
  },

  capital_ratio(p) {
    const t = new Trace(), market = 12.5 * num(p, "market_capital"), credit = num(p, "credit_rwa"), op = num(p, "operational_rwa"), cet1 = num(p, "cet1");
    t.add("Market RWA", market, { formula: "12.5\\times K_{market}" });
    const pre = credit + market + op;
    t.add("RWA before the floor", pre, { inputs: { credit, market, operational: op }, reference: "RBC20.4" });
    const base = num(p, "credit_rwa_sa") + 12.5 * num(p, "market_capital_sa") + op, floor = 0.725 * base, rwa = Math.max(pre, floor);
    t.add("Output floor", floor, { formula: "72.5\\%\\times RWA_{SA}", inputs: { base }, reference: "RBC20.4" });
    t.add("RWA used in the ratios", rwa, { formula: "\\max\\{RWA;\\,floor\\}", reference: "RBC20.4" });
    const t1 = cet1 + num(p, "additional_tier1"), r = [cet1, t1, t1 + num(p, "tier2")].map((x) => (rwa ? x / rwa : 0));
    const meets = r[0] >= 0.045 && r[1] >= 0.06 && r[2] >= 0.08;
    t.add("Minimums of 4.5%, 6% and 8% met", meets ? "yes" : "no", { inputs: { CET1: r[0], T1: r[1], Total: r[2] }, reference: "RBC20.1" });
    t.warn("Full 72.5% floor without the phase-in; buffers other than the 2.5% conservation buffer are left out.");
    return { result: { rwa, floor_binds: floor > pre, cet1_ratio: r[0], tier1_ratio: r[1], total_ratio: r[2], cet1_above_7pct: cet1 - 0.07 * rwa, market_share_of_rwa: pre ? market / pre : 0, meets_minimums: meets }, trace: t };
  },
};
