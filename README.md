# EDGAR Research Terminal

Fundamentals and filing search for 31 large US companies (NVDA, AAPL, MSFT, AMZN,
WMT, XOM, ...), built straight from SEC EDGAR data. A Streamlit app has a screener,
company pages, cross-company comparison, semantic filing search, a SQL console, and an
LLM agent. Add companies by editing `TICKERS` in `config.py`.

![Company page: NVIDIA's key figures, revenue by quarter, and margins](docs/company.png)

The agent's LLM router sends each question to the right tool:

- **SQL**: exact quarterly numbers from SEC XBRL data, stored in DuckDB
- **RAG**: narrative answers with citations, from 10-K and 10-Q text stored in ChromaDB
- **Both**: a number plus the explanation behind it

![Ask tab: the agent explains Intel's gross margin change, with cited filings, a step trace, and its SQL](docs/ask.png)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your name/email (the SEC requires a contact)
```

## Build the data (no API key needed)

| Step | Script | Output |
|---|---|---|
| 1 | `python fetch_data.py` | `data/raw/<TICKER>/`: XBRL facts + filing list, and `companies.csv` |
| 2 | `python build_quarters.py` | `data/quarters.csv`: ~2,000 rows, one per company-quarter |
| 2b | `python verify_quarters.py` | Continuity, Q4 plausibility, and 8 earnings-release checks |
| 3 | `python charts.py NVDA` | static PNGs for one company (optional) |
| 4 | `python load_db.py` | `data/sec.duckdb`: `quarters`, `companies`, and a `ttm` view |
| 5 | `python fetch_filings.py` | `data/filings/<TICKER>/`: latest 10-K + 2 latest 10-Qs (93 filings) |
| 6 | `python build_index.py` | `data/chroma/`: ~16,600 labeled chunks (~25 min on a laptop) |
| 6b | `python check_sections.py` | MD&A / Risk Factors coverage across every filing |

## Use it

By default this uses a free local model through Ollama, with no account or API key:

```bash
brew install ollama
ollama serve          # leave running in its own terminal
ollama pull qwen3:4b-instruct  # ~2.5 GB, fits an 8 GB Mac
```

To use Claude instead (better answers, paid), set `LLM_PROVIDER=anthropic` and
`ANTHROPIC_API_KEY` in `.env`. Only `llm.py` changes between the two.

```bash
python rag.py "What does NVIDIA say about export controls?"
python agent.py "Why did Intel's gross margin change in its latest quarter?"
streamlit run app.py
python evaluate.py
```

## Design decisions

**Why work from period dates instead of XBRL's `fy`/`fp` fields?** Those fields describe
the *filing*, not the number. A FY2027 10-Q re-reports the FY2026 quarter as a comparison,
and that number is also tagged fy=2027.

**How is Q4 computed?** No filing covers Q4 on its own, because the 10-K reports the full
year. So Q4 = annual total − (Q1 + Q2 + Q3). The script subtracts the same Q1–Q3 values
the table shows, not the 9-month year-to-date figure, because later filings sometimes
restate a quarter by a few million dollars. EPS is left blank for Q4, since per-share
numbers can't be subtracted: the share count changes every quarter.
`verify_quarters.py` checks that the four quarters sum to the 10-K total for every year,
and that 8 derived Q4s match company earnings releases (within $2M of rounding).

**Multi-company traps (each found on real data):**
- *Different tags, same line item.* Revenue appears under 5 XBRL concepts, and companies
  switch between them. ExxonMobil uses two at once for different things. So each fiscal
  year uses ONE concept for all four quarters, and the `revenue_concept` column records which.
- *Restatements.* After IBM spun off Kyndryl, the 10-K restated annual revenue but the old
  10-Qs weren't refiled, so mixing the two gave a $1.9B "Q4". Values are taken **as first
  reported** (point-in-time, no look-ahead), falling back to restated figures only when
  that makes Q4 implausible.
- *Stock splits.* As-first-reported EPS jumps 10x across NVIDIA's 2024 split, so per-share
  values use the newest (split-adjusted) filing.
- *Fiscal calendars.* Apple ends in September, Walmart in January, and Costco's Q4 is 16
  weeks. Fiscal year = calendar year the year ends in, and the Compare tab plots by
  calendar date so companies line up.
- *Ticker moved to a new entity.* In 2026 ExxonMobil's ticker moved to a new holding
  company with no financial history, so `CIK_OVERRIDES` points XOM at the original CIK.
- *Capex tags.* NVIDIA, Amazon, Chevron, PepsiCo and Qualcomm tag capex as
  `PaymentsToAcquireProductiveAssets`, not the usual PP&E tag.

**Section detection across companies:** "Item 2" means different things in different
places. The table of contents repeats every heading. Microsoft repeats "PART II / Item 7"
as a header on every page. Pfizer quotes "Item 1A. Risk Factors" inside its MD&A.
McDonald's has no Item headings at all. So the parser: (1) accepts Items only in forward
order within a Part, which drops cross-references and page headers; (2) only allows Items
that exist in that Part of a 10-Q; (3) falls back to standalone title lines. Result: the
full MD&A is found in 28 of 31 10-Ks. IBM, Pfizer and ExxonMobil keep theirs in an
annual-report section outside the usual Item structure, so it is missing or incomplete.

**Data quirk found:** FY2011 Q2 is tagged with two end dates a day apart (Jul 31 and
Aug 1). Quarter ends within 5 days of each other are merged into one.

**How sections are detected.** "Item 2" means MD&A in a 10-Q Part I, stock buybacks in
10-Q Part II, and Properties in a 10-K, so the parser tracks which Part it's in. The table
of contents repeats every heading, so for each item the parser keeps the occurrence with
the most text under it.

**Why a router?** Embedding search is weak at exact numbers and arithmetic. SQL can't
explain *why*. The router uses structured output, so its choice is always valid JSON.

**Guardrails around a small model.** The free 4B local model gets facts wrong in
predictable ways, so plain code checks its output:
- *Invented filters.* It sometimes fills in tickers or a fiscal period the question never
  mentioned. Tickers come from string-matching the question (tickers, names, aliases like
  "Google" and possessives like "Intel's"). A period is kept only if the question names one.
- *Wrong route.* "Why did X's margin change?" sometimes went to Risk Factors only. A
  why-plus-metric question is forced to SQL + MD&A.
- *Invalid SQL.* The DuckDB error is fed back to the model, for up to 3 attempts in total.
- *Number handling.* It turned 0.8068 into prose wrongly and once filled in missing dollar
  figures. The SQL result is pre-formatted (80.7%, $54.23B, company names) before the
  model sees it, and the prompt forbids numbers that aren't in the data.
- *Rambling.* Output length is capped per step (router 300 tokens, answer 700).
  This took a cross-company question from 2+ minutes to about 10 seconds.
- *Model choice.* Plain `qwen3:4b` is a "thinking" model that wrote its reasoning into the
  answers; `qwen3:4b-instruct` doesn't.

**RAG details.** Chunks carry metadata (form, fiscal period, section), so the router can
narrow a search to, say, Risk Factors. NVIDIA repeats the same risk paragraphs in every
filing, so near-duplicate chunks (over 50% shared 8-word phrases) are collapsed and only
the newest copy is kept.

**Why a swappable LLM layer?** Every model call goes through `llm.ask()`, so moving
between a free local model and a hosted one changes a single setting. Structured output
(a JSON schema the reply must match) works with both providers.

**SQL safety.** The model writes the SQL, so DuckDB is opened read-only and only a single
SELECT/WITH statement is allowed.

**Known limits.** Filing search covers each company's latest 10-K and two 10-Qs, so the
agent can give an older quarter's numbers but often can't explain them. The evaluation set
is 8 questions and checks for the key number, or a keyword plus a citation, not the whole
explanation. It is a regression check, not a benchmark. This is a
research project, not investment advice.

**Ideas to extend it:** add banks (they need different line items), try other chunk
sizes, add segment revenue from XBRL dimensional facts, add balance-sheet items.
