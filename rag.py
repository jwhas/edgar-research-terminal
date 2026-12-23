"""RAG over the filing text: retrieve relevant chunks, then answer with citations.

Retrieval details worth knowing for interviews:
  * Metadata filters. The router can restrict search to one section
    (e.g. Risk Factors) and/or a fiscal period, which removes most
    irrelevant hits before similarity is even computed.
  * De-duplication. NVIDIA repeats the same risk-factor paragraphs in
    every filing. Without dedup, the top 8 hits can be one paragraph
    from 8 filings. We keep the newest copy of near-identical text.
  * Citations. Each chunk is numbered [1], [2], ... and the model is told
    to cite them, so every claim can be traced to a filing and section.
"""
import sys

import chromadb

from config import CHROMA_COLLECTION, CHROMA_DIR
from llm import ask

_col = None


def collection():
    global _col
    if _col is None:
        _col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(CHROMA_COLLECTION)
    return _col


def shingles(text, n=8):
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def overlap(a, b):
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def retrieve(question, k=8, tickers=None, section=None, fiscal_period=None):
    filters = [{"section": section}] if section else []
    if tickers:
        filters.append({"ticker": tickers[0]} if len(tickers) == 1 else {"ticker": {"$in": tickers}})
    if fiscal_period:
        filters.append({"fiscal_period": fiscal_period})
    where = filters[0] if len(filters) == 1 else ({"$and": filters} if filters else None)
    res = collection().query(query_texts=[question], n_results=k * 3, where=where)
    hits = [{"text": d, **m, "distance": dist} for d, m, dist in
            zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
    # Dedup: two chunks sharing over half their 8-word phrases are the same
    # passage copied into another filing. Keep only the newest filing's copy.
    hits.sort(key=lambda h: h["filed"], reverse=True)
    kept = []
    for h in hits:
        h["_sh"] = shingles(h["text"])
        if not any(overlap(h["_sh"], o["_sh"]) > 0.5 for o in kept):
            kept.append(h)
    kept.sort(key=lambda h: h["distance"])
    out = [{k: v for k, v in h.items() if k != "_sh"} for h in kept]
    return out[:k]


SYSTEM = """You answer questions about public companies using excerpts from their SEC filings.
Use only the excerpts. Cite each claim with the excerpt number, like [2].
If the excerpts don't contain the answer, say so plainly. Keep answers under 250 words."""


def format_context(hits):
    return "\n\n".join(
        f"[{i}] {h['text']}"
        for i, h in enumerate(hits, start=1))


def answer(question, tickers=None, section=None, fiscal_period=None):
    hits = retrieve(question, tickers=tickers, section=section, fiscal_period=fiscal_period)
    if not hits and fiscal_period:  # period filter too strict; retry without it
        hits = retrieve(question, tickers=tickers, section=section)
    if not hits:
        return {"answer": "No matching filing text found.", "sources": []}
    text = ask(SYSTEM, f"Excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}", max_tokens=700)
    sources = [{"n": i, "ticker": h["ticker"], "form": h["form"], "text": h["text"], "period": h["fiscal_period"],
                "section": h["section"], "url": h["url"]} for i, h in enumerate(hits, 1)]
    return {"answer": text, "sources": sources}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What does NVIDIA say about export controls to China?"
    r = answer(q)
    print(r["answer"], "\n")
    for s in r["sources"]:
        print(f"[{s['n']}] {s['ticker']} {s['form']} {s['period']} {s['section']}")
