"""Step 2: turn raw XBRL facts into one clean row per company per fiscal quarter.

Traps in the raw data this handles:

1. `fy` / `fp` on each fact describe the FILING, not the period. A 10-Q
   re-reports last year's quarter for comparison, tagged with this year's fy.
   So only each fact's start/end dates are used.

2. There is no Q4 filing; the 10-K reports the full year. So
       Q4 = annual total - (Q1 + Q2 + Q3)
   using the same Q1-Q3 values shown in the table, so the four rows always
   add up to the 10-K. Per-share values (EPS) can't be derived this way
   (share counts change every quarter), so Q4 EPS is left blank.

3. Some items (cash flow, capex) are only reported year-to-date in 10-Qs
   (3, 6, 9 months). A quarter is then YTD(this quarter) - YTD(last quarter).

4. Companies tag the same line item with different concepts, and switch
   over time (e.g. SalesRevenueNet -> RevenueFromContractWithCustomer... in
   2018). Worse, one company can use two concepts for different things:
   ExxonMobil's "Revenues" is total revenue and other income, while its
   "RevenueFromContract..." is a sub-line. Mixing them inside one year would
   make Q4 = annual - Q1..Q3 garbage. So for each metric and each fiscal
   year, the script picks ONE concept that covers the whole year, and
   records which one it used (revenue_concept column).

5. Fiscal years differ by company (Apple ends in September, Walmart in
   January, Costco has a 16-week Q4). Fiscal year = the calendar year it
   ends in, except years ending in the first week of January (52/53-week
   calendars), which belong to the prior year.
"""
import json
from datetime import date

import pandas as pd

from config import COMPANIES_CSV, QUARTERS_CSV, companyfacts_path

METRICS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "research_and_development": ["ResearchAndDevelopmentExpense",
                                 "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "eps_diluted": ["EarningsPerShareDiluted"],
}
PER_SHARE = {"eps_diluted"}
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


def days(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def shift(d, n):
    return date.fromordinal(date.fromisoformat(d).toordinal() + n).isoformat()


def load_facts(us_gaap, concept, latest=False):
    """{(start, end): value} for one concept's duration facts, AS FIRST REPORTED.

    When a company restates (IBM after spinning off Kyndryl, Pfizer after
    Upjohn), later 10-Ks restate the annual totals but the old 10-Qs are
    never refiled. Mixing a restated annual with original quarters makes
    the derived Q4 nonsense (IBM Q4 2020 came out at $1.9B). Using the
    earliest filing for every period keeps all four quarters on the same
    basis. It's also "point-in-time" data: what investors actually saw then.
    """
    rows = []
    for facts in us_gaap.get(concept, {}).get("units", {}).values():
        for f in facts:
            if "start" in f and f.get("form") in FORMS:
                rows.append((f["filed"], f["start"], f["end"], f["val"]))
    out = {}
    for filed, s_, e, v in sorted(rows, reverse=latest):
        out.setdefault((s_, e), v)
    return out


def merged(facts_list):
    """Union of several concepts' facts, earlier concepts winning. Used only
    to find fiscal-year and quarter boundaries, never for values."""
    out = {}
    for f in facts_list:
        for k, v in f.items():
            out.setdefault(k, v)
    return out


def fiscal_years(rev):
    """Fiscal years as a chain of non-overlapping ~12-month periods.

    Some filers also tag trailing-12-month or pro-forma annual figures that
    overlap real fiscal years; taking periods in order and skipping any that
    overlap the previous one drops those.
    """
    chain = []
    for s, e in sorted((k for k in rev if 350 <= days(*k) <= 380), key=lambda k: k[1]):
        if not chain or s > chain[-1][1]:
            chain.append((s, e))
    latest_end = max((e for _, e in rev), default=None)
    if chain and latest_end > chain[-1][1]:
        chain.append((shift(chain[-1][1], 1), None))  # current year, no 10-K yet
    return chain


def fy_label(fy_end):
    d = date.fromisoformat(fy_end)
    return d.year - 1 if d.month == 1 and d.day <= 7 else d.year


def quarter_ends(facts, fy_start, fy_end):
    ends = set()
    for s, e in facts:
        if fy_start <= s and (fy_end is None or e < fy_end):
            if (80 <= days(s, e) <= 120 and s >= fy_start) or (s == fy_start and days(s, e) < 300):
                if days(fy_start, e) < 300:
                    ends.add(e)
    merged = []
    for e in sorted(ends):  # tagging slips: same quarter with ends a few days apart
        if merged and days(merged[-1], e) <= 5:
            merged[-1] = e
        else:
            merged.append(e)
    return merged


def quarter_value(facts, fy_start, qs, qe, metric):
    if (qs, qe) in facts:
        return facts[(qs, qe)]
    if metric in PER_SHARE:
        return None
    ytd_now = facts.get((fy_start, qe))
    if ytd_now is None:
        return None
    if qs == fy_start:
        return ytd_now
    ytd_prev = facts.get((fy_start, shift(qs, -1)))
    return None if ytd_prev is None else ytd_now - ytd_prev


def derive_q4(facts, fy_start, fy_end, year_rows, metric):
    if metric in PER_SHARE:
        return None
    annual = facts.get((fy_start, fy_end))
    q123 = [r[metric] for r in year_rows]
    if annual is None or len(q123) != 3 or any(v is None for v in q123):
        return None
    return annual - sum(q123)


def year_values(concept_facts, metric, fy_start, fy_end, bounds):
    """Values for one metric across a year's quarters, all from one concept."""
    best = None
    for concept, facts in concept_facts:
        vals = []
        for qi, (qs, qe) in enumerate(bounds, start=1):
            if qi == 4:
                vals.append(derive_q4(facts, fy_start, fy_end, [{metric: v} for v in vals], metric))
            else:
                vals.append(quarter_value(facts, fy_start, qs, qe, metric))
        filled = sum(v is not None for v in vals)
        if filled == len(bounds):
            return concept, vals
        if best is None or filled > best[2]:
            best = (concept, vals, filled)
    return (best[0], best[1]) if best and best[2] else (None, [None] * len(bounds))


def plausible_q4(vals):
    q3, q4 = vals[2], vals[3]
    return q3 is not None and q4 is not None and q4 > 0 and 0.25 <= q4 / q3 <= 4


def build_company(ticker):
    us_gaap = json.loads(companyfacts_path(ticker).read_text())["facts"].get("us-gaap", {})
    bases = {b: {m: [(c, load_facts(us_gaap, c, latest=(b == "latest"))) for c in cs if c in us_gaap]
                 for m, cs in METRICS.items()} for b in ("first", "latest")}
    rev = merged([f for _, f in bases["first"]["revenue"]])
    rows, prev_fy = [], None
    for fy_start, fy_end in fiscal_years(rev):
        fy = fy_label(fy_end) if fy_end else (prev_fy + 1 if prev_fy else None)
        prev_fy = fy
        q_ends = quarter_ends(rev, fy_start, fy_end)
        if fy is None or (fy_end and len(q_ends) != 3) or not q_ends or len(q_ends) > 3:
            continue
        bounds, s = [], fy_start
        for e in q_ends + ([fy_end] if fy_end else []):
            bounds.append((s, e))
            s = shift(e, 1)
        year_rows = [{"ticker": ticker, "fiscal_year": fy, "fiscal_quarter": qi,
                      "period_start": qs, "period_end": qe, "derived_q4": qi == 4}
                     for qi, (qs, qe) in enumerate(bounds, start=1)]
        # Default to as-first-reported. If that gives an implausible Q4 (a
        # spin-off mid-year, like IBM/Kyndryl in 2021, changes the basis
        # between the 10-Qs and the 10-K), use the restated figures instead.
        basis = "first"
        _, rv = year_values(bases["first"]["revenue"], "revenue", fy_start, fy_end, bounds)
        if len(rv) == 4 and not plausible_q4(rv):
            _, rv2 = year_values(bases["latest"]["revenue"], "revenue", fy_start, fy_end, bounds)
            if plausible_q4(rv2):
                basis = "latest"
        for m in METRICS:
            # Per-share values always use the newest filing: after a stock split
            # (NVDA 10:1 in 2024) later filings restate EPS on the new share
            # count, and as-first-reported EPS would jump 10x mid-series.
            b = "latest" if m in PER_SHARE else basis
            concept, vals = year_values(bases[b][m], m, fy_start, fy_end, bounds)
            for r, v in zip(year_rows, vals):
                r[m] = v
                r["basis"] = basis
                if m == "revenue":
                    r["revenue_concept"] = concept
        rows.extend(year_rows)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Gross profit is often not tagged (Apple, Amazon); compute it when possible.
    df["gross_profit"] = df.gross_profit.fillna(df.revenue - df.cost_of_revenue)
    return df


def main():
    companies = pd.read_csv(COMPANIES_CSV)
    frames = []
    for t in companies.ticker:
        df = build_company(t)
        if df.empty:
            print(f"  {t:<6} no usable quarters")
            continue
        frames.append(df)
        last = df.iloc[-1]
        print(f"  {t:<6} {len(df):>3} quarters  FY{df.fiscal_year.min()}-FY{last.fiscal_year} Q{last.fiscal_quarter}"
              f"  latest rev ${last.revenue/1e9:,.1f}B")
    q = pd.concat(frames, ignore_index=True)
    q["gross_margin"] = (q.gross_profit / q.revenue).round(4)
    q["operating_margin"] = (q.operating_income / q.revenue).round(4)
    q["net_margin"] = (q.net_income / q.revenue).round(4)
    q["free_cash_flow"] = q.operating_cash_flow - q.capex
    q = q.sort_values(["ticker", "period_end"])
    q["revenue_yoy"] = q.groupby("ticker").revenue.pct_change(4, fill_method=None).round(4)
    q["label"] = "FY" + q.fiscal_year.astype(str) + " Q" + q.fiscal_quarter.astype(str)
    q.to_csv(QUARTERS_CSV, index=False)
    print(f"wrote {QUARTERS_CSV.name}: {len(q)} rows, {q.ticker.nunique()} companies")


if __name__ == "__main__":
    main()
