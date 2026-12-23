"""Sanity checks on quarters.csv across every company.

1. Continuity: each quarter starts the day after the previous one ends.
   A gap or overlap means a missed or double-counted quarter.
2. Derived Q4 plausibility: Q4 revenue is positive and within 0.25x-4x of
   Q3. A wild Q4 usually means the annual and quarterly figures came from
   different XBRL concepts.
3. Margins in a sane range (gross margin between -100% and 100%).
4. External check: NVIDIA's derived Q4 vs its earnings press releases.

Prints every flagged row instead of failing, because some flags are real:
  TSLA FY2012 Q4: revenue really did jump 6x as Model S deliveries began.
  CAT FY2009, IBM FY2011: early XBRL (2009-2011) was tagged inconsistently.
"""
import pandas as pd

from build_quarters import shift
from config import QUARTERS_CSV

# (ticker, fiscal year): (Q4 revenue, Q4 net income) in $M, from earnings releases.
PRESS_RELEASE_Q4 = {("NVDA", 2022): (7_643, 3_003), ("NVDA", 2023): (6_051, 1_414),
                    ("NVDA", 2024): (22_103, 12_285), ("NVDA", 2025): (39_331, 22_091),
                    ("AAPL", 2025): (102_466, 27_466), ("MSFT", 2025): (76_441, 27_233),
                    ("AMZN", 2024): (187_792, 20_004), ("COST", 2025): (86_156, 2_610)}


def main():
    q = pd.read_csv(QUARTERS_CSV).sort_values(["ticker", "period_end"])
    flags = []

    for t, g in q.groupby("ticker"):
        prev = g.period_end.shift()
        bad = g[prev.notna() & (g.period_start != prev.map(lambda d: shift(d, 1) if isinstance(d, str) else d))]
        flags += [(t, r.label, "gap/overlap before this quarter") for r in bad.itertuples()]
        q3 = g.revenue.shift()
        q4 = g[g.derived_q4 & g.revenue.notna()]
        for r in q4.itertuples():
            prior = q3.loc[r.Index]
            if r.revenue <= 0 or (pd.notna(prior) and not 0.25 <= r.revenue / prior <= 4):
                flags.append((t, r.label, f"implausible Q4 revenue {r.revenue/1e9:.2f}B vs Q3 {prior/1e9:.2f}B"))
    for r in q[(q.gross_margin < -1) | (q.gross_margin > 1)].itertuples():
        flags.append((r.ticker, r.label, f"gross margin {r.gross_margin:.2f}"))

    for (t, fy), (rev, ni) in PRESS_RELEASE_Q4.items():
        r = q[(q.ticker == t) & (q.fiscal_year == fy) & (q.fiscal_quarter == 4)].iloc[0]
        if abs(r.revenue / 1e6 - rev) > 2 or abs(r.net_income / 1e6 - ni) > 2:
            flags.append((t, r.label, f"Q4 {r.revenue/1e6:,.0f}/{r.net_income/1e6:,.0f} vs release {rev:,}/{ni:,}"))

    print(f"{len(q)} rows, {q.ticker.nunique()} companies, "
          f"{q.derived_q4.sum()} derived Q4s, checked against 8 earnings releases")
    for f in flags:
        print("  FLAG", *f)
    print("no flags" if not flags else f"{len(flags)} flags")


if __name__ == "__main__":
    main()
