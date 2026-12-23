"""Step 1: download XBRL 'company facts' and filing lists for every ticker.

Company facts = every number a company has tagged in its 10-Ks and 10-Qs
(revenue, net income, ...), each with its period, form and filing date.
Ticker -> CIK (the SEC's company ID) comes from the SEC's own ticker file.
"""
import csv
import json
import time

import requests

from config import (CIK_OVERRIDES, COMPANIES_CSV, HEADERS, TICKER_MAP_PATH, TICKERS,
                    companyfacts_path, submissions_path)


def get(url):
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    time.sleep(0.15)  # SEC limit: 10 requests/second
    return r.json()


def ticker_to_cik():
    if not TICKER_MAP_PATH.exists():
        TICKER_MAP_PATH.write_text(json.dumps(get("https://www.sec.gov/files/company_tickers.json")))
    rows = json.loads(TICKER_MAP_PATH.read_text()).values()
    return {r["ticker"]: str(r["cik_str"]).zfill(10) for r in rows}


def main():
    ciks = ticker_to_cik()
    companies = []
    for t in TICKERS:
        cik = CIK_OVERRIDES.get(t) or ciks.get(t)
        if not cik:
            print(f"  {t}: not in SEC ticker file, skipped")
            continue
        companyfacts_path(t).parent.mkdir(parents=True, exist_ok=True)
        for path, url in [(companyfacts_path(t), f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"),
                          (submissions_path(t), f"https://data.sec.gov/submissions/CIK{cik}.json")]:
            if not path.exists():
                path.write_text(json.dumps(get(url)))
        sub = json.loads(submissions_path(t).read_text())
        companies.append({"ticker": t, "cik": cik, "name": sub["name"],
                          "sic": sub.get("sic", ""), "industry": sub.get("sicDescription", ""),
                          "fiscal_year_end": sub.get("fiscalYearEnd", "")})
        print(f"  {t:<6} {cik}  {sub['name']}")
    with COMPANIES_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(companies[0]))
        w.writeheader()
        w.writerows(companies)
    print(f"{len(companies)} companies -> {COMPANIES_CSV.name}")


if __name__ == "__main__":
    main()
