"""Step 6: split filings into labeled sections, chunk them, embed into ChromaDB.

Section detection is the part that matters most for answer quality. A
question about risks should search Risk Factors, not the exhibit list.

How a filing is laid out:
  10-K: Item 1 Business, Item 1A Risk Factors, Item 7 MD&A, Item 7A Market
        Risk, Item 8 Financial Statements, ... (one flat list of items)
  10-Q: Part I  - Item 1 Financial Statements, Item 2 MD&A, Item 3 Market Risk
        Part II - Item 1 Legal Proceedings, Item 1A Risk Factors, Item 2 ...
So "Item 2" means MD&A in a 10-Q Part I, but stock buybacks in a 10-Q
Part II and Properties in a 10-K. We track the current Part to tell them apart.

Two other traps:
  * The table of contents repeats every heading at the top. We keep, for
    each section, the occurrence with the most text after it, so the TOC
    entry (a few words) loses to the real section (pages of text).
  * Inline XBRL filings carry a hidden <ix:header> block full of tagged
    data; it's removed before extracting text.
"""
import json
import re
import warnings

import chromadb
import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from config import (CHROMA_COLLECTION, CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE,
                    FILINGS_DIR, QUARTERS_CSV)

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# A Part heading is the whole line ("PART II", "Part II. Other Information"),
# not a cross-reference like "Part II, Item 7 of the Company's Annual Report".
PART_RE = re.compile(r"^part\s+(iv|iii|ii|i)\s*(?:[.:\u2014-]\s*[a-z ]*)?$", re.I)
ITEM_RE = re.compile(r"^item\s*(\d{1,2}[abc]?)\s*[.:\u2014-]?\s*(.*)$", re.I)

# Items that can exist in each part of a 10-Q. Anything else is a cross-reference.
TENQ_ITEMS = {"I": {"1", "2", "3", "4"}, "II": {"1", "1A", "2", "3", "4", "5", "6"}}

ITEM_ORDER = ["1", "1A", "1B", "1C", "2", "3", "4", "5", "6", "7", "7A", "8", "9", "9A",
              "9B", "9C", "10", "11", "12", "13", "14", "15", "16"]

# Rank of the item that ends a full listing (table of contents).
LAST_RANK = {"10-K": ITEM_ORDER.index("15"), "10-Q": ITEM_ORDER.index("5")}

# Title-based fallback for filings that don't label sections with "Item N"
# (McDonald's, Intel) or bury the label: a short line that IS the title.
TITLE_RES = {
    "MD&A": re.compile(r"^(item\s*\d\.?\s*)?management[\u2019']?s discussion and analysis"
                       r"( of financial condition and results of operations)?\.?$", re.I),
    "Risk Factors": re.compile(r"^(item\s*1a\.?\s*)?risk factors\.?$", re.I),
}
# Lines that end an MD&A / Risk Factors section found by title.
STOP_RE = re.compile(
    r"^(item\s*\d{1,2}[abc]?\b|part\s+i|quantitative and qualitative disclosures?|controls and procedures"
    r"|financial statements and supplementary data|report of independent registered public accounting firm"
    r"|consolidated (statements?|balance sheets?) of|unresolved staff comments|legal proceedings"
    r"|unregistered sales of equity|exhibits$|signatures$|management[\u2019']?s report on internal control"
    r"|risk factors\.?$|management[\u2019']?s discussion and analysis)", re.I)

SECTIONS = {
    "10-K": {"1": "Business", "1A": "Risk Factors", "3": "Legal Proceedings",
             "7": "MD&A", "7A": "Market Risk", "8": "Financial Statements",
             "15": "Financial Statements"},  # NVIDIA puts statements in Item 15
    "10-Q": {("I", "1"): "Financial Statements", ("I", "2"): "MD&A",
             ("I", "3"): "Market Risk", ("II", "1"): "Legal Proceedings",
             ("II", "1A"): "Risk Factors"},
}


def html_to_lines(path):
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for tag in soup.find_all(["ix:header", "script", "style"]):
        tag.decompose()
    lines = (re.sub(r"\s+", " ", l).strip() for l in soup.get_text("\n").split("\n"))
    # Drop page furniture: bare page numbers and repeated "Table of Contents" links.
    return [l for l in lines if l and not l.isdigit() and l.lower() != "table of contents"]


def split_sections(lines, form):
    """Return {section_name: text}.

    Pass 1, Item headings: walk the lines tracking Part and Item. Items in a
    filing's body only move forward (1, 1A, 2, ...), so an Item that goes
    backwards within the same Part is a cross-reference inside the text
    ("see Item 1A. Risk Factors") or a running page header, and is ignored.
    A change of Part resets the order (the table of contents lists Part II
    before the body's Part I). In a 10-Q, an Item that can't exist in the
    current Part (Item 5 in Part I) is also a cross-reference.
    For each item, the occurrence with the most text wins, which beats the
    table-of-contents entry.

    Pass 2, titles: if MD&A or Risk Factors is still missing or tiny, look
    for a standalone title line and read until the next major heading.
    """
    headings = []
    part, last = "I", -1
    for i, line in enumerate(lines):
        if len(line) > 160:
            continue
        if m := PART_RE.match(line):
            new_part = m.group(1).upper()
            if new_part != part:  # same Part again = running page header (Microsoft)
                part, last = new_part, -1
                headings.append((i, part, None))
        elif m := ITEM_RE.match(line):
            item = m.group(1).upper()
            rank = ITEM_ORDER.index(item) if item in ITEM_ORDER else -1
            if rank < last and last >= LAST_RANK[form]:
                # Going backwards right after the final item: the table of
                # contents ended and the body began without a Part heading
                # (Oracle starts at "Item 1", Netflix at "Item 2").
                last = -1
                part = "I"
            if rank <= last:
                continue  # cross-reference or page header, not a new heading
            if form == "10-Q" and item not in TENQ_ITEMS.get(part, set()):
                continue  # e.g. "Item 5" quoted inside Part I's MD&A (Walmart)
            last = rank
            headings.append((i, part, item))

    best = {}
    for n, (start, part, item) in enumerate(headings):
        if item is None:
            continue
        end = headings[n + 1][0] if n + 1 < len(headings) else len(lines)
        key = item if form == "10-K" else (part, item)
        name = SECTIONS[form].get(key)
        if not name:
            continue
        body = "\n".join(lines[start + 1:end])
        if len(body) > len(best.get(key, ("", ""))[1]):
            best[key] = (name, body)

    out = {}
    for name, body in best.values():
        out[name] = (out.get(name, "") + "\n" + body).strip()

    for name, title_re in TITLE_RES.items():
        have = out.get(name, "")
        if len(have) >= 5_000:
            continue
        if form == "10-Q" and name == "Risk Factors" and have:
            continue  # a one-line "no material changes since the 10-K" is the real section
        found = by_title(lines, title_re)
        if len(found) > len(out.get(name, "")):
            out[name] = found
    return out


def by_title(lines, title_re):
    """Longest run of text after a standalone title line, up to the next major heading."""
    best = ""
    for i, line in enumerate(lines):
        if len(line) <= 120 and title_re.match(line):
            j = i + 1
            while j < len(lines) and not (len(lines[j]) <= 120 and STOP_RE.match(lines[j])):
                j += 1
            body = "\n".join(lines[i + 1:j])
            if len(body) > len(best):
                best = body
    return best


def chunk(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Pack paragraphs into ~size-char chunks, carrying `overlap` chars forward."""
    chunks, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:]
        cur = f"{cur}\n{para}" if cur else para
        while len(cur) > size * 2:  # one giant paragraph
            chunks.append(cur[:size])
            cur = cur[size - overlap:]
    if cur.strip():
        chunks.append(cur)
    return [c for c in chunks if len(c) > 100]


def period_label(ticker, form, period_end, quarters):
    row = quarters[(quarters.ticker == ticker) & (quarters.period_end == period_end)]
    if row.empty:
        return period_end
    r = row.iloc[0]
    return f"FY{r.fiscal_year}" if form == "10-K" else f"FY{r.fiscal_year} Q{r.fiscal_quarter}"


def index_filing(col, f, quarters):
    """Chunk one filing's sections and add them to the collection."""
    sections = split_sections(html_to_lines(FILINGS_DIR / f["file"]), f["form"])
    label = period_label(f["ticker"], f["form"], f["period"], quarters)
    ids, docs, metas = [], [], []
    for section, text in sections.items():
        for i, c in enumerate(chunk(text)):
            ids.append(f"{f['file']}::{section}::{i}")
            docs.append(f"[{f['ticker']} {f['form']} {label} | {section}]\n{c}")
            metas.append({"ticker": f["ticker"], "form": f["form"], "period_end": f["period"],
                          "filed": f["filed"], "fiscal_period": label, "section": section,
                          "url": f["url"], "chunk": i})
    for i in range(0, len(ids), 500):
        col.add(ids=ids[i:i + 500], documents=docs[i:i + 500], metadatas=metas[i:i + 500])
    return label, {s_: len(t) for s_, t in sections.items()}, len(ids)


def refresh():
    """Re-index only filings whose section split changed (after a parser fix)."""
    from collections import Counter
    manifest = json.loads((FILINGS_DIR / "manifest.json").read_text())
    quarters = pd.read_csv(QUARTERS_CSV)
    col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(CHROMA_COLLECTION)
    for f in manifest:
        sections = split_sections(html_to_lines(FILINGS_DIR / f["file"]), f["form"])
        want = {s_: len(chunk(t)) for s_, t in sections.items() if chunk(t)}
        got = Counter(m["section"] for m in col.get(where={"url": f["url"]}, include=["metadatas"])["metadatas"])
        if want != dict(got):
            col.delete(where={"url": f["url"]})
            _, _, n = index_filing(col, f, quarters)
            print(f"re-indexed {f['file']}: {dict(got)} -> {want}")
    print(f"collection: {col.count()} chunks")


def main():
    manifest = json.loads((FILINGS_DIR / "manifest.json").read_text())
    quarters = pd.read_csv(QUARTERS_CSV)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    col = client.create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})

    report = []
    for f in manifest:
        lines = html_to_lines(FILINGS_DIR / f["file"])
        sections = split_sections(lines, f["form"])
        label = period_label(f["ticker"], f["form"], f["period"], quarters)
        ids, docs, metas = [], [], []
        for section, text in sections.items():
            for i, c in enumerate(chunk(text)):
                ids.append(f"{f['file']}::{section}::{i}")
                c = f"[{f['ticker']} {f['form']} {label} | {section}]\n{c}"
                docs.append(c)
                metas.append({"ticker": f["ticker"], "form": f["form"], "period_end": f["period"], "filed": f["filed"],
                              "fiscal_period": label, "section": section, "url": f["url"],
                              "chunk": i})
        for i in range(0, len(ids), 500):
            col.add(ids=ids[i:i + 500], documents=docs[i:i + 500], metadatas=metas[i:i + 500])
        sizes = {s: len(t) for s, t in sections.items()}
        report.append((f["file"], label, sizes, len(ids)))
        print(f"{f['file']:<26} {label:<12} {len(ids):>4} chunks  "
              + ", ".join(f"{s} {n/1000:.0f}k" for s, n in sizes.items()))
    print(f"\ncollection '{CHROMA_COLLECTION}': {col.count()} chunks")


if __name__ == "__main__":
    main()
