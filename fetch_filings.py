"""Step 5: download filing HTML for RAG: each company's latest 10-K plus its
most recent 10-Qs (TEXT_10Q_COUNT in config.py).

URL pattern:
  https://www.sec.gov/Archives/edgar/data/<CIK>/<accession without dashes>/<document>
"""
import json
import time

import pandas as pd
import requests

from config import COMPANIES_CSV, FILINGS_DIR, HEADERS, TEXT_10Q_COUNT, submissions_path


def pick(ticker):
    recent = json.loads(submissions_path(ticker).read_text())["filings"]["recent"]
    rows = [dict(zip(("form", "accession", "document", "filed", "period"), r)) for r in
            zip(recent["form"], recent["accessionNumber"], recent["primaryDocument"],
                recent["filingDate"], recent["reportDate"])]
    tenk = [r for r in rows if r["form"] == "10-K"][:1]
    tenq = [r for r in rows if r["form"] == "10-Q"][:TEXT_10Q_COUNT]
    return tenk + tenq


def main():
    companies = pd.read_csv(COMPANIES_CSV, dtype={"cik": str})
    manifest = []
    for c in companies.itertuples():
        folder = FILINGS_DIR / c.ticker
        folder.mkdir(parents=True, exist_ok=True)
        for f in pick(c.ticker):
            name = f"{f['form']}_{f['period']}.htm"
            path = folder / name
            url = (f"https://www.sec.gov/Archives/edgar/data/{int(c.cik)}/"
                   f"{f['accession'].replace('-', '')}/{f['document']}")
            if not path.exists():
                r = requests.get(url, headers=HEADERS, timeout=90)
                r.raise_for_status()
                path.write_bytes(r.content)
                time.sleep(0.15)
            manifest.append({**f, "ticker": c.ticker, "file": f"{c.ticker}/{name}", "url": url})
        print(f"  {c.ticker:<6} {', '.join(m['form'] + ' ' + m['period'] for m in manifest if m['ticker'] == c.ticker)}")
    (FILINGS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(manifest)} filings")


if __name__ == "__main__":
    main()
