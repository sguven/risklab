/**
 * TypeScript port of backend/risklab_engine/frtb/rules.py and calcs/frtb.py.
 * Python is the reference; scripts/parity.ts checks every output field against it.
 * Parameter values below mirror backend/risklab_engine/params/mar*.json.
 */
import { normPpf } from "./math";
import { Trace } from "./trace";

type Inputs = Record<string, unknown>;
type Runner = (p: Inputs) => { result: Record<string, unknown>; trace: Trace };

const num = (p: Inputs, k: string) => Number(p[k]);
const str = (p: Inputs, k: string) => String(p[k]);
const bool = (p: Inputs, k: string) => p[k] === true || p[k] === "true";
const yes = (b: boolean) => (b ? "yes" : "no");
const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0);

// ---------------------------------------------------------------- parameters
const TENOR_RW: Record<string, number> = { "0.25": 0.017, "0.5": 0.017, "1": 0.016, "2": 0.013, "3": 0.012, "5": 0.011, "10": 0.011, "15": 0.011, "20": 0.011, "30": 0.011 };
const GAMMA = 0.5;
const LGD: Record<string, number> = { equity: 1, non_senior: 1, senior: 0.75, covered_bond: 0.25 };
const RANK: Record<string, number> = { equity: 0, non_senior: 1, senior: 2, covered_bond: 3 };
const DRC_RW: Record<string, number> = { AAA: 0.005, AA: 0.02, A: 0.03, BBB: 0.06, BB: 0.15, B: 0.3, CCC: 0.5, Unrated: 0.15, Defaulted: 1 };
const YEAR = 365, WINDOW = 90, OBS = 250;
const MULTIPLIERS = [1.5, 1.5, 1.5, 1.5, 1.5, 1.7, 1.76, 1.83, 1.88, 1.92, 2.0];

// ---------------------------------------------------------------- rules
const tenorCorrelation = (a: number, b: number) => Math.max(Math.exp((-0.03 * Math.abs(a - b)) / Math.min(a, b)), 0.4);

function scenarioCorrelation(c: number, sc: string): number {
  if (sc === "high") return Math.min(1.25 * c, 1);
  if (sc === "low") return Math.max(2 * c - 1, 0.75 * c);
  return c;
}

function sbmBucket(ws: [number, number][], sc: string): number {
  let total = 0;
  for (const [k, wk] of ws) for (const [m, wm] of ws) total += (k === m ? 1 : scenarioCorrelation(tenorCorrelation(k, m), sc)) * wk * wm;
  return Math.sqrt(Math.max(0, total));
}

function sbmAcross(b: [number, number][], sc: string): number {
  const g = scenarioCorrelation(GAMMA, sc);
  const total = (s: number[]) => {
    let cross = 0;
    s.forEach((x, i) => s.forEach((y, j) => { if (i !== j) cross += g * x * y; }));
    return sum(b.map(([k]) => k * k)) + cross;
  };
  let v = total(b.map(([, s]) => s));
  if (v < 0) v = total(b.map(([k, s]) => Math.max(Math.min(s, k), -k)));
  return Math.sqrt(Math.max(0, v));
}

function backtestZone(k: number): [string, number] {
  return [k >= 10 ? "red" : k >= 5 ? "amber" : "green", MULTIPLIERS[Math.min(k, 10)]];
}

function binomialTail(k: number, n: number, p: number): number {
  if (k <= 0) return 1;
  let pmf = Math.pow(1 - p, n), total = 0;
  for (let i = 0; i <= n; i++) {
    if (i >= k) total += pmf;
    pmf *= (((n - i) / (i + 1)) * p) / (1 - p);
  }
  return total;
}

export function lcgNormals(seed: number, n: number): number[] {
  let x = (seed * 7919) % 2147483647 || 1;
  const out: number[] = [];
  for (let i = 0; i < n + 10; i++) {
    x = (48271 * x) % 2147483647;
    if (i >= 10) out.push(normPpf(x / 2147483647));
  }
  return out;
}

function ranks(v: number[]): number[] {
  const r = new Array<number>(v.length);
  v.map((_, i) => i).sort((a, b) => v[a] - v[b]).forEach((idx, k) => { r[idx] = k; });
  return r;
}

function spearman(a: number[], b: number[]): number {
  const ra = ranks(a), rb = ranks(b), m = (a.length - 1) / 2;
  const cov = sum(ra.map((x, i) => (x - m) * (rb[i] - m)));
  return cov / Math.sqrt(sum(ra.map((x) => (x - m) ** 2)) * sum(rb.map((x) => (x - m) ** 2)));
}

function ksDistance(a: number[], b: number[]): number {
  const cdf = (v: number[], x: number) => v.filter((y) => y <= x).length / v.length;
  return Math.max(...[...a, ...b].map((x) => Math.abs(cdf(a, x) - cdf(b, x))));
}

function plaZone(rho: number, ks: number): "green" | "amber" | "red" {
  if (rho < 0.7 || ks > 0.12) return "red";
  return rho > 0.8 && ks < 0.09 ? "green" : "amber";
}

// ---------------------------------------------------------------- calcs
export const frtbRunners: Record<string, Runner> = {
  sbm_girr_delta(p) {
    const t = new Trace();
    const reduced = bool(p, "reduced_weights");
    const weigh = (tn: number, key: string): [number, number] => [tn, (num(p, key) / 0.0001) * (reduced ? TENOR_RW[String(tn)] / Math.sqrt(2) : TENOR_RW[String(tn)])];
    const ws: Record<string, [number, number][]> = {
      USD: [weigh(2, "usd_2y"), weigh(5, "usd_5y"), weigh(10, "usd_10y"), weigh(30, "usd_30y")],
      EUR: [weigh(5, "eur_5y"), weigh(10, "eur_10y")],
    };
    const S = (c: string) => sum(ws[c].map(([, w]) => w));
    for (const c of Object.keys(ws)) {
      t.add(`${c} bucket: net weighted sensitivity S_b`, S(c), { formula: "S_b=\\sum_k RW_k\\,s_k,\\quad s_k=PV01_k/0.0001", inputs: Object.fromEntries(ws[c].map(([tn, w]) => [`WS_${tn}y`, w])), reference: "MAR21.4" });
    }
    const out: Record<string, number> = {};
    for (const sc of ["low", "medium", "high"]) {
      const kUsd = sbmBucket(ws.USD, sc), kEur = sbmBucket(ws.EUR, sc);
      out[sc] = sbmAcross([[kUsd, S("USD")], [kEur, S("EUR")]], sc);
      t.add(`Delta capital, ${sc} correlations`, out[sc], { formula: "\\sqrt{\\sum_b K_b^2+\\sum_b\\sum_{c\\ne b}\\gamma_{bc}S_bS_c}", inputs: { K_USD: kUsd, K_EUR: kEur, gamma: scenarioCorrelation(GAMMA, sc) }, reference: "MAR21.6" });
    }
    const capital = Math.max(out.low, out.medium, out.high);
    const binding = ["low", "medium", "high"].find((s) => out[s] === capital)!;
    const gross = sum(Object.values(ws).flat().map(([, w]) => Math.abs(w)));
    t.add("Capital = largest scenario", capital, { formula: "\\max(\\text{low},\\text{medium},\\text{high})", reference: "MAR21.7" });
    t.warn("GIRR delta only: one curve per currency, no vega, curvature, inflation or cross-currency basis.");
    t.warn("The binding correlation scenario is chosen for the whole SBM portfolio; with one risk class that is this number.");
    return { result: { capital, binding_scenario: binding, low: out.low, medium: out.medium, high: out.high, gross_weighted: gross, diversification: gross ? 1 - capital / gross : 0 }, trace: t };
  },

  drc_nonsec(p) {
    const t = new Trace();
    const leg = (name: "long" | "short") => {
      const isLong = name === "long", sen = str(p, `${name}_seniority`), px = num(p, `${name}_price`);
      const n = isLong ? num(p, "long_notional") : -num(p, "short_notional");
      const raw = LGD[sen] * n + n * (px - 1);
      const gross = isLong ? Math.max(raw, 0) : Math.min(raw, 0);
      t.add(`Gross JTD, ${name}`, gross, { formula: isLong ? "\\max(LGD\\times N+P\\&L,0)" : "\\min(LGD\\times N+P\\&L,0)", inputs: { LGD: LGD[sen], N: n, price: px }, reference: "MAR22.11" });
      const w = Math.min(Math.max(num(p, `${name}_maturity`), 0.25), 1);
      t.add(`Maturity-weighted JTD, ${name}`, gross * w, { formula: "JTD\\times\\min(\\max(M,0.25),1)", inputs: { weight: w }, reference: "MAR22.15" });
      return gross * w;
    };
    const L = leg("long"), Sh = leg("short"), same = bool(p, "same_issuer");
    let netLong = L, netShort = Math.abs(Sh);
    const rwLong = DRC_RW[str(p, "long_rating")], rwShort = same ? rwLong : DRC_RW[str(p, "short_rating")];
    const offset = same && RANK[str(p, "short_seniority")] <= RANK[str(p, "long_seniority")];
    if (offset) {
      netLong = Math.max(L + Sh, 0); netShort = Math.max(-(L + Sh), 0);
      t.add("Same obligor, short not senior to long: full offset", L + Sh, { reference: "MAR22.19" });
    } else if (same) t.warn("Same obligor, but the short is senior to the long, so MAR22.19 does not allow offsetting.");
    const total = netLong + netShort, hbr = total ? netLong / total : 0;
    t.add("Hedge benefit ratio", hbr, { formula: "HBR=\\frac{\\sum netJTD_{long}}{\\sum netJTD_{long}+\\sum|netJTD_{short}|}", inputs: { net_long: netLong, net_short: netShort }, reference: "MAR22.23" });
    const drc = Math.max(rwLong * netLong - hbr * rwShort * netShort, 0);
    t.add("Bucket DRC", drc, { formula: "\\max\\left[\\sum RW\\,netJTD_{long}-HBR\\sum RW\\,|netJTD_{short}|,\\,0\\right]", inputs: { RW_long: rwLong, RW_short: rwShort }, reference: "MAR22.25" });
    const unhedged = rwLong * L;
    t.warn("One bucket and one position per side; securitisations and the correlation trading portfolio are not covered.");
    return { result: { drc, hedge_benefit_ratio: hbr, net_long_jtd: netLong, net_short_jtd: netShort, offset_applied: offset, drc_without_short: unhedged, hedge_saving: unhedged ? 1 - drc / unhedged : 0 }, trace: t };
  },

  rfet_check(p) {
    const t = new Trace();
    const n = num(p, "observations"), gs = num(p, "gap_start"), gd = num(p, "gap_days"), available = YEAR - gd;
    const days = [...new Set(Array.from({ length: n }, (_, i) => Math.floor(((2 * i + 1) * available) / (2 * n))))].map((d) => (d >= gs ? d + gd : d));
    t.add("Countable observations (one per day at most)", days.length, { inputs: { reported: n }, reference: "MAR31.13" });
    let worst = Infinity;
    for (let s = 0; s <= YEAR - WINDOW; s++) worst = Math.min(worst, days.filter((d) => d >= s && d < s + WINDOW).length);
    t.add("Fewest observations in any 90-day period", worst, { formula: "\\min_s \\#\\{d: s\\le d<s+90\\}", reference: "MAR31.13" });
    const c1 = days.length >= 24 && worst >= 4, c2 = days.length >= 100;
    t.add("Criterion 1: at least 24, and at least 4 in every 90 days", yes(c1), { reference: "MAR31.13" });
    t.add("Criterion 2: at least 100", yes(c2), { reference: "MAR31.13" });
    t.warn("Observations are spread evenly outside the gap; a bank tests actual trade and quote dates.");
    t.warn("Passing is necessary, not sufficient: the data must also meet the MAR31.26 principles.");
    return { result: { passes_rfet: c1 || c2, treatment: c1 || c2 ? "modellable candidate (ES)" : "NMRF (SES)", countable_observations: days.length, worst_90_day_count: worst, criterion_1: c1, criterion_2: c2 }, trace: t };
  },

  backtest_traffic_light(p) {
    const t = new Trace();
    const apl = num(p, "actual_exceptions"), hpl = num(p, "hypothetical_exceptions"), c = num(p, "true_coverage"), k = Math.max(apl, hpl);
    t.add("Governing exception count", k, { formula: "\\max(\\text{APL count},\\text{HPL count})", inputs: { APL: apl, HPL: hpl }, reference: "MAR32.5" });
    const [zone, mult] = backtestZone(k);
    t.add(`Zone: ${zone}; multiplier`, mult, { reference: "MAR32.9" });
    const pGood = binomialTail(k, OBS, 0.01);
    t.add("Chance of this many or more if the model is right", pGood, { formula: "P(X\\ge k),\\;X\\sim\\mathrm{Bin}(250,\\,0.01)", inputs: { k } });
    const falseAlarm = binomialTail(5, OBS, 0.01), missed = 1 - binomialTail(5, OBS, 1 - c);
    t.add("Chance a model with the what-if coverage still shows green", missed, { formula: "P(X\\le 4),\\;X\\sim\\mathrm{Bin}(250,\\,1-c)", inputs: { c } });
    const deskOk = num(p, "desk_exceptions_99") <= 12 && num(p, "desk_exceptions_975") <= 30;
    t.add("Desk stays eligible for the IMA on backtesting", yes(deskOk), { inputs: { limit_99: 12, "limit_97.5": 30 }, reference: "MAR32.19" });
    t.warn("Probabilities assume independent exceptions; in practice they cluster in volatile periods.");
    return { result: { zone, multiplier: mult, governing_exceptions: k, prob_if_model_right: pGood, false_alarm_rate: falseAlarm, bad_model_stays_green: missed, desk_passes: deskOk }, trace: t };
  },

  pla_test(p) {
    const t = new Trace();
    const u = num(p, "unexplained"), v = num(p, "vol_ratio"), b = num(p, "bias");
    const z = lcgNormals(num(p, "seed"), 2 * OBS), hpl = z.slice(0, OBS);
    const rtpl = hpl.map((x, i) => (v * (x + u * z[OBS + i])) / Math.sqrt(1 + u * u) + b);
    t.add("Simulate paired daily HPL and RTPL", `${OBS} days`, { formula: "RTPL=v\\,\\frac{HPL+u\\,\\varepsilon}{\\sqrt{1+u^2}}+b", inputs: { u, v, b } });
    const rho = spearman(hpl, rtpl), ks = ksDistance(hpl, rtpl), zone = plaZone(rho, ks);
    t.add("Spearman correlation of ranks", rho, { formula: "\\rho_S=\\mathrm{corr}(R_{HPL},R_{RTPL})", reference: "MAR32.38" });
    t.add("Kolmogorov-Smirnov distance", ks, { formula: "\\max_x|F_{HPL}(x)-F_{RTPL}(x)|", reference: "MAR32.41" });
    t.add("PLA zone", zone, { reference: "MAR32.42" });
    t.warn("Synthetic normal P&L; a bank uses the desk's own 250-day HPL and RTPL series.");
    const consequence = { green: "IMA, no surcharge", amber: "IMA with capital surcharge", red: "standardised approach" }[zone];
    return { result: { zone, consequence, spearman: rho, ks }, trace: t };
  },

  ima_capital(p) {
    const t = new Trace();
    const [zone, mc] = backtestZone(num(p, "exceptions"));
    t.add("Multiplier m_c (1.5 plus backtesting add-on)", mc, { inputs: { exceptions: num(p, "exceptions") }, reference: "MAR33.42" });
    const latest = num(p, "imcc_latest") + num(p, "ses_latest"), average = mc * num(p, "imcc_avg") + num(p, "ses_avg");
    const ca = Math.max(latest, average);
    t.add("C_A, approved desks before default risk", ca, { formula: "\\max\\{IMCC_{t-1}+SES_{t-1};\\;m_c\\,IMCC_{avg}+SES_{avg}\\}", inputs: { latest, average }, reference: "MAR33.41" });
    const drc = Math.max(num(p, "drc_latest"), num(p, "drc_avg"));
    t.add("DRC, greater of latest and 12-week average", drc, { reference: "MAR33.22" });
    const ima = ca + drc, amber = num(p, "sa_amber"), saGa = num(p, "sa_green") + amber, cu = num(p, "sa_ineligible");
    const k = saGa ? (0.5 * amber) / saGa : 0;
    t.add("k", k, { formula: "k=0.5\\times\\frac{\\sum_{i\\in A}SA_i}{\\sum_{i\\in G,A}SA_i}", reference: "MAR33.45" });
    const surcharge = k * Math.max(0, saGa - ima);
    t.add("PLA amber surcharge", surcharge, { formula: "k\\cdot\\max\\{0,\\,SA_{G,A}-IMA_{G,A}\\}", inputs: { "SA_G,A": saGa, "IMA_G,A": ima }, reference: "MAR33.45" });
    const saAll = saGa + cu;
    const acr = Math.min(ima + surcharge + cu, saAll) + Math.max(0, ima - saGa);
    t.add("Total market risk capital", acr, { formula: "\\min\\{IMA_{G,A}+\\text{surcharge}+C_U;\\;SA_{all}\\}+\\max\\{0;\\,IMA_{G,A}-SA_{G,A}\\}", inputs: { C_U: cu, SA_all: saAll }, reference: "MAR33.43" });
    const rwa = acr * 12.5;
    t.add("Risk-weighted assets", rwa, { formula: "12.5\\times ACR", reference: "MAR33.46" });
    t.warn("SA for all desks is taken as the sum of the three SA inputs; a real SA run would diversify across desks.");
    return { result: { total_capital: acr, rwa, multiplier: mc, backtesting_zone: zone, c_a: ca, drc, surcharge, sa_all_desks: saAll, saving_vs_sa: saAll ? 1 - acr / saAll : 0 }, trace: t };
  },
};
