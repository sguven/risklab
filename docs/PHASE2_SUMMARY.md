# Phase 2 — FRTB education: summary

_2026-12-22. Regulatory baseline: Basel Framework, versions in force on that date (MAR21 as revised 2026-03-23)._

## Delivered

- **Learning content.** Market Risk Foundations (13/13) and Introduction to FRTB (7/7) are complete. With the six
  SA, IMA, validation and capital topics added earlier the same day, 27 of 61 topics are written.
- **Calculations.** 17 new calculations since Phase 1 (22 in total), each in Python and TypeScript, parity-tested field by field.
- **Regulatory library.** 38 new provision pages (51 in total) covering RBC20, RBC25, MAR11, MAR12, MAR20 to MAR23
  and MAR30 to MAR33. The pending MAR33.17 formula is transcribed.
- **Links.** bis.org links point to the exact chapter version and paragraph.
- **Fixes.** Layout overflow on phones, list markers, squeezed sliders, broken quiz answers in "Why Basel
  introduced FRTB" and "Foreign exchange risk", and exercises failing in tabs left open during a deployment.

## Not done, and why

- **PostgreSQL models, content sync and server-side progress** (item 3 and part of item 4 of the Phase 2 plan). The published site
  is static and has no server to run them. Progress stays in the browser. They become useful with accounts or the AI layer.
- **Full MAR21 risk weight tables** (item 5) belong to the SA Lab in Phase 3. Only GIRR delta is transcribed.

## Interpretation choices

- MAR32.19 is read as "more than 12 at 99% or more than 30 at 97.5%".
- `ima_capital` takes SA for all desks as the sum of its three SA inputs, without cross-desk diversification.
- `book_switch` uses a straight-line run-off; RBC25.15 leaves the pattern to agreement with the supervisor.
- `capital_ratio` applies the full 72.5% floor without the RBC90 phase-in.
- Stress scenarios are invented for teaching.
