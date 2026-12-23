"""Shared settings for every script in the project."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# The SEC requires every automated request to identify who is making it:
# "Name email@example.com". Requests without it get blocked (HTTP 403).
# Put yours in .env as SEC_USER_AGENT="Your Name you@example.com".
USER_AGENT = os.getenv("SEC_USER_AGENT", "sec-rag-project contact@example.com")
HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}

# Companies to cover. Any US-listed ticker works: CIKs (the SEC's permanent
# company IDs) are looked up from the SEC's ticker file. Banks and insurers
# are left out because their income statements use different line items.
TICKERS = [
    # semis
    "NVDA", "AMD", "INTC", "AVGO", "QCOM", "TXN", "MU",
    # software / internet
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "ORCL", "CRM", "ADBE", "NFLX", "CSCO", "IBM",
    # consumer / retail
    "TSLA", "COST", "WMT", "KO", "PEP", "NKE", "MCD", "DIS",
    # health / energy / industrial
    "JNJ", "PFE", "XOM", "CVX", "CAT",
]

# Tickers whose current SEC registrant has no financial history yet. In
# late 2026 ExxonMobil moved its ticker to a new holding company; the
# 10-K/10-Q history still lives under the original Exxon Mobil Corp CIK.
CIK_OVERRIDES = {"XOM": "0000034088"}

# Filing text per company for RAG: latest 10-K + this many recent 10-Qs.
TEXT_10Q_COUNT = 2

# Paths
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FILINGS_DIR = DATA_DIR / "filings"
CHARTS_DIR = ROOT / "charts"
TICKER_MAP_PATH = RAW_DIR / "company_tickers.json"
COMPANIES_CSV = DATA_DIR / "companies.csv"
QUARTERS_CSV = DATA_DIR / "quarters.csv"
DUCKDB_PATH = DATA_DIR / "sec.duckdb"
CHROMA_DIR = DATA_DIR / "chroma"
CHROMA_COLLECTION = "sec_filings"


def companyfacts_path(ticker):
    return RAW_DIR / ticker / "companyfacts.json"


def submissions_path(ticker):
    return RAW_DIR / ticker / "submissions.json"

# Chunking for RAG (characters, not tokens).
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# LLM
MODEL = "claude-opus-5-5"

for d in (DATA_DIR, RAW_DIR, FILINGS_DIR, CHARTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
