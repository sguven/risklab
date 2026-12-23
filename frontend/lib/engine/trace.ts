/** Calculation trace, mirroring backend/risklab_engine/core/trace.py. */
import type { TraceStep } from "../api";

export class Trace {
  steps: TraceStep[] = [];
  warnings: string[] = [];
  add(label: string, output: unknown, opts: { formula?: string; inputs?: Record<string, unknown>; reference?: string | null } = {}) {
    this.steps.push({ step: this.steps.length + 1, label, formula: opts.formula ?? null, inputs: opts.inputs ?? {}, output: fmt(output), reference: opts.reference ?? null });
  }
  warn(m: string) { this.warnings.push(m); }
}

function fmt(v: unknown): string {
  if (typeof v === "number") return Math.abs(v) >= 1000 ? v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : Number(v.toPrecision(6)).toString();
  return String(v);
}
