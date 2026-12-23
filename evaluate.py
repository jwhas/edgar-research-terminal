"""Small evaluation: does the router pick the right tool, and are SQL numbers right?

Expected numbers come straight from DuckDB (ground truth), so this checks
the whole SQL path: routing -> SQL generation -> answer formatting.
RAG answers are checked for a keyword and at least one citation.

Every question costs API calls (about 3 each), so it asks before running.
Usage:  python evaluate.py        (or  python evaluate.py --yes)
"""
import re
import sys

import duckdb

from agent import run
from config import DUCKDB_PATH


def truth(sql):
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    v = con.execute(sql).fetchone()[0]
    con.close()
    return v


LATEST = "QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1"

CASES = [
    {"q": "What was NVIDIA's total revenue in FY2026 Q3?", "route": {"sql"},
     "value": truth("SELECT revenue FROM quarters WHERE ticker='NVDA' AND label='FY2026 Q3'")},
    {"q": "What was Apple's net income in the fourth quarter of fiscal 2025?", "route": {"sql"},
     "value": truth("SELECT net_income FROM quarters WHERE ticker='AAPL' AND label='FY2025 Q4'")},
    {"q": "What was Microsoft's total revenue for fiscal year 2026?", "route": {"sql"},
     "value": truth("SELECT sum(revenue) FROM quarters WHERE ticker='MSFT' AND fiscal_year=2026")},
    {"q": "Which company had the highest operating margin in its latest quarter?", "route": {"sql"},
     "value": truth(f"SELECT operating_margin FROM quarters {LATEST} ORDER BY operating_margin DESC LIMIT 1")},
    {"q": "What risks does NVIDIA describe related to export controls?", "route": {"rag"},
     "keyword": "export"},
    {"q": "What does Tesla say about competition in electric vehicles?", "route": {"rag"},
     "keyword": "compet"},
    {"q": "What does Apple say about supply chain concentration in China?", "route": {"rag"},
     "keyword": "china"},
    {"q": "What was NVIDIA's gross margin in FY2026 Q1 and why did it change?", "route": {"both", "sql"},
     "value": truth("SELECT gross_margin FROM quarters WHERE ticker='NVDA' AND label='FY2026 Q1'")},
]


def numbers_in(text):
    """All numbers in the answer, scaled by B/M/% so $57.0B -> 57e9, 60.5% -> 0.605."""
    out = []
    for num, unit in re.findall(r"\$?(\d[\d,]*(?:\.\d+)?)\s*(billion|million|B|M|%)?", text):
        v = float(num.replace(",", ""))
        unit = (unit or "").lower()
        v *= {"billion": 1e9, "b": 1e9, "million": 1e6, "m": 1e6, "%": 0.01}.get(unit, 1)
        out.append(v)
    return out


def close(expected, found, tol=0.01):
    return any(abs(f - expected) <= abs(expected) * tol for f in found)


def main():
    if "--yes" not in sys.argv:
        if input(f"Run {len(CASES)} questions (~{len(CASES)*3} API calls)? [y/N] ").lower() != "y":
            return
    route_ok = ans_ok = 0
    for c in CASES:
        try:
            r = run(c["q"])
        except Exception as e:  # one broken question shouldn't stop the run
            print(f"ERROR {c['q']}: {e}")
            continue
        rt = r["plan"]["route"] in c["route"]
        if "value" in c:
            ok = close(c["value"], numbers_in(r["answer"]))
        else:
            ok = c["keyword"] in r["answer"].lower() and bool(re.search(r"\[\d+\]", r["answer"]))
        route_ok += rt
        ans_ok += ok
        print(f"{'PASS' if rt and ok else 'FAIL'}  route={r['plan']['route']:<4} "
              f"{'' if rt else '(wrong route) '}{'' if ok else '(wrong answer) '}{c['q']}")
        if not ok:
            print(f"      sql: {r['sql']}\n      answer: {r['answer'][:300]!r}")
    n = len(CASES)
    print(f"\nrouting accuracy {route_ok}/{n}   answer accuracy {ans_ok}/{n}")


if __name__ == "__main__":
    main()
