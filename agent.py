"""The research agent: an LLM router picks SQL, RAG, or both for each question.

  "AAPL revenue in FY2025 Q4?"                 -> SQL  (exact numbers, DuckDB)
  "What does Tesla say about tariffs?"         -> RAG  (narrative, filing text)
  "Why did NVDA's gross margin drop in Q1 FY26?" -> BOTH (number + explanation)

Why a router? Embedding search is bad at exact numbers and arithmetic, and
SQL can't explain *why*. Each question goes to the tool that's good at it.

The router also extracts tickers, a filing section and a fiscal period,
which become metadata filters on the vector search.

Safety on the SQL path: DuckDB is opened read-only and only one
SELECT/WITH statement is accepted.
"""
import re
import sys
import time

import duckdb
import pandas as pd

from config import COMPANIES_CSV, DUCKDB_PATH
from llm import ask
from rag import answer as rag_answer

COMPANIES = pd.read_csv(COMPANIES_CSV)
TICKERS = COMPANIES.ticker.tolist()
COMPANY_LIST = ", ".join(f"{r.ticker}={r.name}" for r in COMPANIES.itertuples())
SECTIONS = ["MD&A", "Risk Factors", "Business", "Financial Statements",
            "Market Risk", "Legal Proceedings"]

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["sql", "rag", "both"]},
        "tickers": {"type": "array", "items": {"type": "string", "enum": TICKERS}},
        "section": {"type": "string", "enum": SECTIONS + ["any"]},
        "fiscal_period": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["route", "tickers", "section", "fiscal_period", "reason"],
    "additionalProperties": False,
}

ROUTER_SYSTEM = f"""You route questions about public companies' SEC filings.
Companies: {COMPANY_LIST}
- sql: a number or calculation from quarterly financials (revenue, cost of
  revenue, gross profit, R&D, SG&A, operating income, net income, operating
  cash flow, capex, free cash flow, diluted EPS, margins, YoY growth),
  including rankings and comparisons across companies.
- rag: narrative from 10-K/10-Q text (risks, strategy, products, customers,
  explanations, legal matters).
- both: needs a number AND an explanation.
tickers: only companies the question names by name or ticker. If it names none
  (e.g. "which companies..."), return an empty list. Never list every company.
section: MD&A for explanations of results, Risk Factors for risks, else 'any'.
fiscal_period: 'FY2026 Q3' or 'FY2026' only if the question literally names one; else 'any'.
reason: one short sentence."""

SQL_SYSTEM = """Write one DuckDB SQL query that answers the question.
{schema}
Notes:
- quarters: one row per company (ticker) per fiscal quarter. Money is in US
  dollars (not millions). Margins and revenue_yoy are fractions (0.75 = 75%).
- label looks like 'FY2026 Q3'. Fiscal years differ by company (Apple's ends
  in September), so to compare companies "now", use each ticker's latest row:
  QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1
- ttm view: trailing-twelve-month sums per ticker and quarter.
- Q4 rows are real data (annual minus Q1-Q3). Never filter on derived_q4.
  eps_diluted is NULL for Q4.
- Use the margin columns; don't recompute them. For "how did X change",
  return several consecutive quarters ordered by period_end.
- Always select ticker, label, AND every metric the question asks about or
  that you ORDER BY. Aliases: plain words with underscores.

Examples:
Q: Apple revenue in FY2025 Q4?
SELECT ticker, label, revenue FROM quarters WHERE ticker = 'AAPL' AND label = 'FY2025 Q4'
Q: Microsoft total revenue for fiscal 2026?
SELECT ticker, fiscal_year, sum(revenue) AS revenue, count(*) AS quarters
FROM quarters WHERE ticker = 'MSFT' AND fiscal_year = 2026 GROUP BY ticker, fiscal_year
Q: Top 3 companies by net margin in their latest quarter?
SELECT ticker, label, net_margin FROM quarters
QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1
ORDER BY net_margin DESC LIMIT 3
Q: NVDA gross margin over the last 4 quarters?
SELECT ticker, label, gross_margin FROM quarters WHERE ticker = 'NVDA'
QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) <= 4
ORDER BY period_end
Return only SQL."""

SQL_SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}},
              "required": ["sql"], "additionalProperties": False}

ANSWER_SYSTEM = """You are a financial research assistant. Answer using the SQL
result (exact figures) and, if given, the filing-based answer (keep its [n]
citations). Use ONLY numbers that appear in the SQL result or excerpts; if a
number you'd need isn't there, say it isn't in the data. Never estimate. Format dollars as $X.XB / $X.XM and fractions as percentages.
Name the company and fiscal period for every number. Be direct; no preamble.
Under 200 words."""

# Guardrail: "why" questions need filing text. Small models sometimes route
# them to SQL only, so a keyword rule upgrades them to "both".
WHY_RE = re.compile(r"\b(why|explain|drove|driv(e|en|ers?)|reasons?|caus(e|ed)|because)\b", re.I)


def schema_text(con):
    out = []
    for t in ("quarters", "ttm", "companies"):
        cols = con.execute(f"DESCRIBE {t}").fetchall()
        out.append(f"{t}(" + ", ".join(f"{c[0]} {c[1]}" for c in cols) + ")")
    return "\n".join(out)


def run_sql(question, attempts=3):
    """Generate SQL, run it, and on an error give the model one try to fix it."""
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    prompt, error = question, None
    try:
        for _ in range(attempts):
            sql = ask(SQL_SYSTEM.format(schema=schema_text(con)), prompt,
                      schema=SQL_SCHEMA, effort="low", max_tokens=500)["sql"].strip().rstrip(";")
            if not re.match(r"^\s*(select|with)\b", sql, re.I) or ";" in sql:
                raise ValueError(f"Refusing to run non-SELECT SQL: {sql}")
            try:
                return sql, con.execute(sql).df()
            except duckdb.Error as e:
                error = e
                prompt = f"{question}\n\nThis query failed:\n{sql}\nError: {e}\nWrite a corrected query."
        raise RuntimeError(f"SQL failed after {attempts} tries: {error}")
    finally:
        con.close()


ALIASES = {"GOOGL": ["google", "alphabet"], "META": ["facebook", "meta"], "KO": ["coca-cola", "coke"],
           "JNJ": ["j&j", "johnson"], "XOM": ["exxon"], "WMT": ["walmart"], "COST": ["costco"],
           "MCD": ["mcdonalds"], "DIS": ["disney"], "AVGO": ["broadcom"], "CRM": ["salesforce"]}


def mentioned_tickers(question):
    """Companies named in the question, by ticker or name. Plain string
    matching, so it can't hallucinate. The router's guess is replaced by this."""
    q = re.sub(r"[\u2019']s\b", "", question.lower())   # possessive: "Intel's" -> "intel"
    q = re.sub(r"[\u2019']", "", q)
    found = []
    for r in COMPANIES.itertuples():
        names = ALIASES.get(r.ticker, []) + [re.sub(r"[^a-z0-9 ]", "", r.name.lower()).split()[0]]
        if re.search(rf"\b{r.ticker.lower()}\b", q) or any(len(n) > 3 and re.search(rf"\b{re.escape(n)}\b", q) for n in names):
            found.append(r.ticker)
    return found


METRIC_RE = re.compile(r"\b(margins?|revenue|sales|income|earnings|eps|cash flow|profit|growth|capex)\b", re.I)
PERIOD_RE = re.compile(r"\b(fy\s?\d{2,4}|fiscal|q[1-4]|quarter of)\b", re.I)


def readable(df):
    """Format the SQL result before the model sees it: ratios as percentages,
    dollars as $B/$M, plus company names. Small models copy numbers better
    than they convert them (0.8068 -> 80.7% went wrong in testing)."""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
            continue
        if re.search(r"margin|yoy|growth|pct|ratio", c):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v*100:.1f}%" if abs(v) < 5 else f"{v:.1f}%")
        elif "eps" in c:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"${v:.2f}")
        elif out[c].abs().max() >= 1e6:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"${v/1e9:,.2f}B" if abs(v) >= 1e9 else f"${v/1e6:,.0f}M")
    if "ticker" in out.columns:  # names, so the model never guesses what a ticker is
        out.insert(1, "company", out.ticker.map(dict(zip(COMPANIES.ticker, COMPANIES.name))))
    return out


def run(question):
    t0 = time.time()
    trace = []
    plan = ask(ROUTER_SYSTEM, question, schema=ROUTER_SCHEMA, effort="low", max_tokens=300)
    trace.append(("route", f"{plan['route']}  tickers={plan['tickers'] or 'all'}  "
                           f"section={plan['section']}  period={plan['fiscal_period']}", time.time() - t0))
    # Guardrails: trust string matching over the small model for facts that
    # are literally in the question text.
    named = mentioned_tickers(question)
    if set(named) != set(plan["tickers"]):
        trace.append(("guard", f"tickers {plan['tickers'] or 'all'} -> {named or 'all'} (from question text)",
                      time.time() - t0))
        plan["tickers"] = named
    if plan["fiscal_period"] not in ("any", "") and not PERIOD_RE.search(question):
        trace.append(("guard", f"period {plan['fiscal_period']} -> any (question names none)", time.time() - t0))
        plan["fiscal_period"] = "any"
    if WHY_RE.search(question) and METRIC_RE.search(question) and plan["route"] != "both":
        trace.append(("guard", f"route {plan['route']} -> both, section MD&A (asks why a metric moved)",
                      time.time() - t0))
        plan["route"], plan["section"] = "both", "MD&A"

    section = None if plan["section"] == "any" else plan["section"]
    period = None if plan["fiscal_period"] in ("any", "") else plan["fiscal_period"]
    tickers = plan["tickers"] or None
    result = {"question": question, "plan": plan, "sql": None, "table": None,
              "sources": [], "trace": trace}

    if plan["route"] == "rag":
        r = rag_answer(question, tickers=tickers, section=section, fiscal_period=period)
        trace.append(("rag", f"{len(r['sources'])} chunks retrieved", time.time() - t0))
        result.update(answer=r["answer"], sources=r["sources"])
        return result

    sql, df = run_sql(question)
    trace.append(("sql", f"{len(df)} rows", time.time() - t0))
    result.update(sql=sql, table=df)
    shown = readable(df.head(40))
    context = f"SQL:\n{sql}\n\nResult:\n{shown.to_string(index=False)}"
    if plan["route"] == "both":
        r = rag_answer(question, tickers=tickers, section=section, fiscal_period=period)
        trace.append(("rag", f"{len(r['sources'])} chunks retrieved", time.time() - t0))
        context += f"\n\nFiling-based answer (with citations):\n{r['answer']}"
        result["sources"] = r["sources"]
    result["answer"] = ask(ANSWER_SYSTEM, f"{context}\n\nQuestion: {question}", max_tokens=700)
    trace.append(("answer", "done", time.time() - t0))
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Which 5 companies had the highest operating margin in their latest quarter?"
    r = run(q)
    for step, detail, t in r["trace"]:
        print(f"{t:6.1f}s  {step:<7} {detail}")
    if r["sql"]:
        print("\n" + r["sql"])
    print("\n" + r["answer"])
    for s in r["sources"]:
        print(f"[{s['n']}] {s['ticker']} {s['form']} {s['period']} {s['section']}")
