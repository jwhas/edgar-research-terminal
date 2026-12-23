"""EDGAR research terminal. Run with:  streamlit run app.py

Tabs:
  Screener  - every company's latest quarter, sortable; click a row to open it
  Company   - one company: KPIs, revenue/margin charts, income statement grid
  Compare   - up to 8 companies on one metric
  Filings   - semantic search over 10-K/10-Q text (no LLM, instant)
  SQL       - read-only SQL console on the DuckDB tables
  Ask       - the LLM agent (router -> SQL / RAG / both), with a full trace
"""
import altair as alt
import duckdb
import pandas as pd
import streamlit as st

from config import COMPANIES_CSV, DUCKDB_PATH, QUARTERS_CSV

st.set_page_config(page_title="EDGAR Research Terminal", layout="wide",
                   initial_sidebar_state="collapsed")

# Categorical slots, dark mode, validated on this surface (#14161a):
# all adjacent pairs clear CVD dE >= 10 and contrast >= 3:1.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
TEXT, MUTED, GRID, SURFACE = "#e6e6e6", "#8b919c", "#262a31", "#14161a"
MONO = "'JetBrains Mono', 'SF Mono', Menlo, monospace"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, p, label, input, li, .stMarkdown {{ font-family: Inter, system-ui, sans-serif; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }}
h1, h2, h3 {{ font-weight: 600 !important; letter-spacing: -0.01em; }}
code, pre, .mono, [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {{ font-family: {MONO} !important; }}
[data-testid="stMetric"] {{ background: #1c1f25; border: 1px solid #2a2e36; border-radius: 4px; padding: 10px 14px; }}
[data-testid="stMetricLabel"] p {{ font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: {MUTED}; }}
[data-testid="stMetricValue"] {{ font-size: 22px; }}
.topbar {{ display:flex; align-items:baseline; gap:18px; border-bottom:1px solid #2a2e36; padding-bottom:8px; margin-bottom:6px; }}
.topbar .name {{ font-weight:600; font-size:18px; }}
.topbar .stat {{ font-family:{MONO}; font-size:12px; color:{MUTED}; }}
.topbar .stat b {{ color:{TEXT}; font-weight:500; }}
.tag {{ font-family:{MONO}; font-size:11px; color:{MUTED}; border:1px solid #2a2e36; border-radius:3px; padding:1px 6px; margin-right:6px; }}
.trace {{ font-family:{MONO}; font-size:12px; color:{MUTED}; white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.6; }}
.excerpt {{ font-family:{MONO}; font-size:12px; color:#c9ccd2; background:#1c1f25; border-left:2px solid #2a2e36; padding:8px 12px; white-space:pre-wrap; }}
textarea {{ font-family: {MONO} !important; font-size: 13px !important; }}
.stTabs [data-baseweb="tab"] {{ font-family:{MONO}; font-size:13px; }}
</style>
""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_data
def load(mtime):  # mtime in the cache key: rebuilding quarters.csv refreshes the app
    q = pd.read_csv(QUARTERS_CSV)
    c = pd.read_csv(COMPANIES_CSV, dtype={"cik": str})
    q["fcf_ttm"] = q.groupby("ticker").free_cash_flow.transform(lambda s: s.rolling(4).sum())
    q["revenue_ttm"] = q.groupby("ticker").revenue.transform(lambda s: s.rolling(4).sum())
    return q, c


@st.cache_resource
def collection():
    import chromadb

    from config import CHROMA_COLLECTION, CHROMA_DIR
    return chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(CHROMA_COLLECTION)


def run_sql(sql):
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        df = con.execute(sql).df()
        for c in df.select_dtypes("datetime").columns:  # DATE columns: show 2026-09-30, not a timestamp
            df[c] = df[c].dt.date
        return df
    finally:
        con.close()


Q, C = load(QUARTERS_CSV.stat().st_mtime)
LATEST = Q.sort_values("period_end").groupby("ticker").tail(1).merge(C[["ticker", "name", "industry"]], on="ticker")
NAMES = dict(zip(C.ticker, C.name))
TICKERS = sorted(C.ticker)


def fmt_money(v):
    if pd.isna(v):
        return "—"
    a = abs(v)
    s = f"${a/1e9:,.2f}B" if a >= 1e9 else f"${a/1e6:,.0f}M"
    return f"-{s}" if v < 0 else s


def fmt_pct(v):
    return "—" if pd.isna(v) else f"{v*100:.1f}%"


def styled(chart, title, height=280):
    """Shared dark styling: recessive grid/axes, mono tick labels, legend on top."""
    return (chart.properties(title=title, height=height, background=SURFACE)
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFont="JetBrains Mono", labelFontSize=10,
                            titleFontSize=11, titleFontWeight="normal")
            .configure_legend(labelColor=TEXT, titleColor=MUTED, labelFont="JetBrains Mono",
                              orient="top", labelFontSize=11)
            .configure_title(color=TEXT, anchor="start", fontSize=13, fontWeight=500, font="Inter"))


# ---------- top bar ----------
n_chunks = None
try:
    n_chunks = collection().count()
except Exception:
    pass
st.markdown(
    f"""<div class="topbar"><span class="name">EDGAR Research Terminal</span>
    <span class="stat"><b>{C.shape[0]}</b> companies</span>
    <span class="stat"><b>{len(Q):,}</b> quarters</span>
    <span class="stat"><b>{n_chunks:,}</b> filing chunks</span>
    <span class="stat">XBRL via data.sec.gov · latest period <b>{Q.period_end.max()}</b></span></div>"""
    if n_chunks is not None else
    f"""<div class="topbar"><span class="name">EDGAR Research Terminal</span>
    <span class="stat"><b>{C.shape[0]}</b> companies · <b>{len(Q):,}</b> quarters · index not built</span></div>""",
    unsafe_allow_html=True)

if "ticker" not in st.session_state:
    st.session_state.ticker = "NVDA"

tab_scr, tab_co, tab_cmp, tab_fil, tab_sql, tab_ask = st.tabs(
    ["SCREENER", "COMPANY", "COMPARE", "FILINGS", "SQL", "ASK"])


# ---------- screener ----------
with tab_scr:
    f1, f2, f3 = st.columns([2, 2, 3])
    industry = f1.multiselect("Industry", sorted(LATEST.industry.dropna().unique()), placeholder="All industries")
    min_rev = f2.number_input("Min TTM revenue ($B)", 0.0, 1000.0, 0.0, step=10.0)
    sort_by = f3.segmented_control("Sort", ["TTM revenue", "Rev YoY", "Gross margin", "Op margin", "Net margin"],
                                   default="TTM revenue")
    v = LATEST.copy()
    if industry:
        v = v[v.industry.isin(industry)]
    v = v[(v.revenue_ttm.fillna(0) / 1e9) >= min_rev]
    sort_col = {"TTM revenue": "revenue_ttm", "Rev YoY": "revenue_yoy", "Gross margin": "gross_margin",
                "Op margin": "operating_margin", "Net margin": "net_margin"}[sort_by or "TTM revenue"]
    v = v.sort_values(sort_col, ascending=False, na_position="last")
    grid = pd.DataFrame({
        "Ticker": v.ticker, "Company": v.name, "Period": v.label, "Ended": v.period_end,
        "Revenue ($B)": v.revenue / 1e9, "TTM rev ($B)": v.revenue_ttm / 1e9,
        "Rev YoY %": v.revenue_yoy * 100, "Gross %": v.gross_margin * 100,
        "Op %": v.operating_margin * 100, "Net %": v.net_margin * 100,
        "TTM FCF ($B)": v.fcf_ttm / 1e9, "EPS (dil)": v.eps_diluted,
    })
    num = lambda f: st.column_config.NumberColumn(format=f)
    sel = st.dataframe(
        grid, hide_index=True, use_container_width=True, height=min(38 + 35 * len(grid), 760),
        on_select="rerun", selection_mode="single-row", key="screener",
        column_config={"Revenue ($B)": num("%.2f"), "TTM rev ($B)": num("%.1f"), "Rev YoY %": num("%+.1f"),
                       "Gross %": num("%.1f"), "Op %": num("%.1f"), "Net %": num("%.1f"),
                       "TTM FCF ($B)": num("%.1f"), "EPS (dil)": num("%.2f"),
                       "Company": st.column_config.TextColumn(width="medium")})
    st.caption("Latest reported quarter per company. Fiscal calendars differ (AAPL ends Sep, WMT Jan), "
               "so 'Period' is each company's own label. Select a row, then open COMPANY.")
    if sel and sel.selection.rows:
        st.session_state.ticker = grid.iloc[sel.selection.rows[0]].Ticker


# ---------- company ----------
with tab_co:
    t = st.selectbox("Company", TICKERS, index=TICKERS.index(st.session_state.ticker),
                     format_func=lambda x: f"{x}  ·  {NAMES[x]}", key="co_pick")
    st.session_state.ticker = t
    co = C[C.ticker == t].iloc[0]
    d = Q[Q.ticker == t].copy()
    last, prev_y = d.iloc[-1], (d.iloc[-5] if len(d) >= 5 else None)

    st.markdown(f'<span class="tag">CIK {co.cik}</span><span class="tag">SIC {co.sic} {co.industry}</span>'
                f'<span class="tag">FY ends {str(co.fiscal_year_end).zfill(4)[:2]}/{str(co.fiscal_year_end).zfill(4)[2:]}</span>'
                f'<span class="tag">latest {last.label} · {last.period_end}</span>'
                f'<a class="tag" href="https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={co.cik}&type=10-&dateb=&owner=include&count=40" target="_blank">EDGAR ↗</a>',
                unsafe_allow_html=True)

    def delta(col, pct_pts=False):
        if prev_y is None or pd.isna(last[col]) or pd.isna(prev_y[col]):
            return None
        if pct_pts:
            return f"{(last[col] - prev_y[col]) * 100:+.1f} pts YoY"
        return f"{(last[col] / prev_y[col] - 1) * 100:+.1f}% YoY" if prev_y[col] else None

    k = st.columns(6)
    k[0].metric("Revenue", fmt_money(last.revenue), delta("revenue"))
    k[1].metric("Gross margin", fmt_pct(last.gross_margin), delta("gross_margin", True))
    k[2].metric("Op margin", fmt_pct(last.operating_margin), delta("operating_margin", True))
    k[3].metric("Net income", fmt_money(last.net_income), delta("net_income"))
    k[4].metric("TTM revenue", fmt_money(last.revenue_ttm))
    k[5].metric("TTM free cash flow", fmt_money(last.fcf_ttm))

    n = st.select_slider("Window", options=[8, 12, 16, 20, 28, 40, len(d)], value=min(16, len(d)),
                         format_func=lambda x: "All" if x == len(d) else f"{x}Q")
    w = d.tail(n).copy()
    w["Revenue ($B)"] = w.revenue / 1e9
    w["Q4 derived"] = w.derived_q4.map({True: "Q4 derived", False: "reported"})

    c1, c2 = st.columns(2)
    bars = alt.Chart(w).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, size=max(4, 520 // n)).encode(
        x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=-60)),
        y=alt.Y("Revenue ($B):Q", title="$B"),
        color=alt.Color("Q4 derived:N", scale=alt.Scale(domain=["reported", "Q4 derived"],
                                                         range=[SERIES[0], "#1757ac"]), title=None),
        tooltip=[alt.Tooltip("label:N", title="Quarter"), alt.Tooltip("period_end:N", title="Ended"),
                 alt.Tooltip("Revenue ($B):Q", format=",.2f"), alt.Tooltip("revenue_yoy:Q", title="YoY", format="+.1%"),
                 alt.Tooltip("Q4 derived:N", title="Source")])
    c1.altair_chart(styled(bars, "Revenue by quarter"), use_container_width=True)

    m = w.melt(id_vars=["label", "period_end"], value_vars=["gross_margin", "operating_margin", "net_margin"],
               var_name="metric", value_name="value")
    m["metric"] = m.metric.map({"gross_margin": "Gross", "operating_margin": "Operating", "net_margin": "Net"})
    hover = alt.selection_point(fields=["label"], nearest=True, on="pointerover", empty=False)
    lines = alt.Chart(m).mark_line(strokeWidth=2).encode(
        x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=-60)),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("metric:N", scale=alt.Scale(domain=["Gross", "Operating", "Net"], range=SERIES[:3]), title=None))
    pts = lines.mark_point(size=60, filled=True).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                                                        tooltip=[alt.Tooltip("label:N", title="Quarter"), "metric:N",
                                                                 alt.Tooltip("value:Q", format=".1%")]).add_params(hover)
    rule = alt.Chart(m).mark_rule(color=MUTED, strokeDash=[3, 3]).encode(x=alt.X("label:N", sort=None)).transform_filter(hover)
    c2.altair_chart(styled(alt.layer(lines, pts, rule), "Margins"), use_container_width=True)

    st.markdown("##### Income statement & cash flow ($M)")
    rows = [("Revenue", "revenue"), ("Cost of revenue", "cost_of_revenue"), ("Gross profit", "gross_profit"),
            ("R&D", "research_and_development"), ("SG&A", "sga"), ("Operating income", "operating_income"),
            ("Net income", "net_income"), ("Diluted EPS ($)", "eps_diluted"), ("Operating cash flow", "operating_cash_flow"),
            ("Capex", "capex"), ("Free cash flow", "free_cash_flow"), ("Gross margin %", "gross_margin"),
            ("Operating margin %", "operating_margin"), ("Net margin %", "net_margin"), ("Revenue YoY %", "revenue_yoy")]
    show = d.tail(min(n, 12))

    def scaled(col):
        if col.endswith(("margin", "yoy")):
            return (show[col] * 100).round(1)      # percent
        if col == "eps_diluted":
            return show[col].round(2)              # dollars per share
        return (show[col] / 1e6).round(0)          # $ millions
    stmt = pd.DataFrame({lbl: scaled(col).values for lbl, col in rows}).T.astype(float)
    stmt.index = [lbl for lbl, _ in rows]
    stmt.columns = [f"{c}{'*' if dq else ''}" for c, dq in zip(show.label, show.derived_q4)]
    pct_rows = [lbl for lbl, col in rows if col.endswith(("margin", "yoy"))]
    styler = stmt.style.format("{:,.0f}", na_rep="—")
    styler = styler.format("{:,.1f}", subset=pd.IndexSlice[pct_rows, :], na_rep="—")
    styler = styler.format("{:,.2f}", subset=pd.IndexSlice[["Diluted EPS ($)"], :], na_rep="—")
    st.dataframe(styler, use_container_width=True, height=38 + 35 * len(rows))
    st.caption(f"* Q4 derived as 10-K annual minus Q1–Q3; EPS not derivable for Q4. "
               f"Revenue concept: {d.revenue_concept.iloc[-1]}. Basis: as first reported "
               f"(restated only where a mid-year spin-off breaks the math).")
    st.download_button("Download quarters CSV", d.to_csv(index=False).encode(), f"{t}_quarters.csv", "text/csv")


# ---------- compare ----------
with tab_cmp:
    a1, a2, a3 = st.columns([4, 2, 2])
    picks = a1.multiselect("Companies (max 8)", TICKERS, default=["NVDA", "AMD", "INTC", "AVGO"], max_selections=8)
    metric_lbl = a2.selectbox("Metric", ["Revenue", "TTM revenue", "Gross margin", "Operating margin",
                                         "Net margin", "Revenue YoY", "TTM free cash flow"])
    years = a3.select_slider("Since", options=list(range(2012, 2027)), value=2020)
    col = {"Revenue": "revenue", "TTM revenue": "revenue_ttm", "Gross margin": "gross_margin",
           "Operating margin": "operating_margin", "Net margin": "net_margin", "Revenue YoY": "revenue_yoy",
           "TTM free cash flow": "fcf_ttm"}[metric_lbl]
    is_pct = col in ("gross_margin", "operating_margin", "net_margin", "revenue_yoy")
    if picks:
        cd = Q[Q.ticker.isin(picks) & (Q.period_end >= f"{years}-01-01")][["ticker", "label", "period_end", col]].dropna()
        cd["date"] = pd.to_datetime(cd.period_end)
        cd["value"] = cd[col] if is_pct else cd[col] / 1e9
        # Color follows the company: slot fixed by its position in the pick order.
        scale = alt.Scale(domain=picks, range=SERIES[:len(picks)])
        hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
        line = alt.Chart(cd).mark_line(strokeWidth=2).encode(
            x=alt.X("date:T", title="Period end (calendar)"),
            y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%" if is_pct else ",.0f")),
            color=alt.Color("ticker:N", scale=scale, title=None))
        pts = line.mark_point(size=50, filled=True).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=["ticker:N", alt.Tooltip("label:N", title="Fiscal"), alt.Tooltip("period_end:N", title="Ended"),
                     alt.Tooltip("value:Q", format=".1%" if is_pct else ",.2f", title=metric_lbl + ("" if is_pct else " $B"))]
        ).add_params(hover)
        ends = cd.sort_values("date").groupby("ticker").tail(1)
        labels = alt.Chart(ends).mark_text(align="left", dx=6, font="JetBrains Mono", fontSize=11, color=TEXT).encode(
            x="date:T", y="value:Q", text="ticker:N")
        st.altair_chart(styled(alt.layer(line, pts, labels),
                               f"{metric_lbl}{'' if is_pct else ' ($B)'}, by calendar period end", 420),
                        use_container_width=True)
        st.caption("X axis is the calendar date each quarter ended, so companies with different fiscal years line up.")
        # Table bucketed by calendar quarter so different fiscal calendars line up in rows.
        cd["calendar_q"] = cd.date.dt.to_period("Q").astype(str)
        pv = cd.pivot_table(index="calendar_q", columns="ticker", values="value", aggfunc="last")[picks]
        pv = pv.sort_index(ascending=False).head(12)
        st.dataframe(pv.style.format("{:.1%}" if is_pct else "{:,.2f}", na_rep="—"), use_container_width=True)


# ---------- filings search ----------
with tab_fil:
    s1, s2, s3, s4 = st.columns([4, 2, 2, 1])
    query = s1.text_input("Semantic search over 10-K / 10-Q text", placeholder="e.g. tariffs impact on gross margin")
    ft = s2.multiselect("Tickers", TICKERS, placeholder="All")
    fs = s3.multiselect("Sections", ["MD&A", "Risk Factors", "Business", "Financial Statements", "Market Risk",
                                     "Legal Proceedings"], placeholder="All")
    k = s4.number_input("Top k", 3, 50, 10)
    if query:
        try:
            filters = []
            if ft:
                filters.append({"ticker": {"$in": ft}})
            if fs:
                filters.append({"section": {"$in": fs}})
            where = None if not filters else filters[0] if len(filters) == 1 else {"$and": filters}
            res = collection().query(query_texts=[query], n_results=int(k), where=where)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                head = (f'<span class="tag">{meta["ticker"]}</span><span class="tag">{meta["form"]} {meta["fiscal_period"]}</span>'
                        f'<span class="tag">{meta["section"]}</span><span class="tag">sim {1 - dist:.3f}</span>'
                        f'<span class="tag">filed {meta["filed"]}</span><a class="tag" href="{meta["url"]}" target="_blank">source ↗</a>')
                body = doc.split("\n", 1)[1] if doc.startswith("[") else doc
                st.markdown(head, unsafe_allow_html=True)
                st.markdown(f'<div class="excerpt">{body[:1400]}</div>', unsafe_allow_html=True)
                st.write("")
        except Exception as e:
            st.error(f"Index not available: {e}")
    else:
        st.caption("Embeddings: all-MiniLM-L6-v2 (local ONNX), cosine distance, ChromaDB. "
                   "Chunks are ~1,500 chars with 200-char overlap, tagged with ticker, form, period and section.")


# ---------- SQL console ----------
with tab_sql:
    examples = {
        "Latest quarter, ranked by operating margin":
            "SELECT ticker, label, period_end, round(operating_margin*100,1) AS op_margin_pct,\n"
            "       round(revenue/1e9,2) AS revenue_b\nFROM quarters\n"
            "QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1\n"
            "ORDER BY operating_margin DESC",
        "TTM revenue leaders":
            "SELECT ticker, label, round(revenue_ttm/1e9,1) AS revenue_ttm_b,\n"
            "       round(free_cash_flow_ttm/1e9,1) AS fcf_ttm_b\nFROM ttm\n"
            "QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1\n"
            "ORDER BY revenue_ttm DESC",
        "Semis: revenue growth, last 8 quarters":
            "SELECT ticker, label, round(revenue/1e9,2) AS revenue_b, round(revenue_yoy*100,1) AS yoy_pct\n"
            "FROM quarters WHERE ticker IN ('NVDA','AMD','INTC','AVGO','QCOM','TXN','MU')\n"
            "QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) <= 8\n"
            "ORDER BY ticker, period_end",
        "Which XBRL revenue concept each company uses":
            "SELECT ticker, revenue_concept, min(label) AS first, max(label) AS last, count(*) AS quarters\n"
            "FROM quarters GROUP BY 1, 2 ORDER BY 1, 3",
    }
    e1, e2 = st.columns([3, 1])
    ex = e1.selectbox("Example", list(examples))
    sql = st.text_area("SQL (read-only DuckDB)", examples[ex], height=150, key=f"sql_{ex}")
    if e2.button("Run query", type="primary", use_container_width=True) or sql:
        try:
            out = run_sql(sql)
            st.caption(f"{len(out):,} rows")
            st.dataframe(out, use_container_width=True, hide_index=True, height=min(38 + 35 * len(out), 600))
        except Exception as e:
            st.error(str(e))
    with st.expander("Schema"):
        st.code(run_sql("SELECT table_name, string_agg(column_name || ' ' || data_type, ', ') AS cols "
                        "FROM information_schema.columns GROUP BY 1").to_string(index=False), language="text")


# ---------- ask (agent) ----------
with tab_ask:
    st.caption("Local model (Ollama, qwen3:4b-instruct) routes each question to SQL, filing search, or both. "
               "Expect ~30–90 s per answer on a laptop.")
    presets = ["", "Which 5 companies had the highest operating margin in their latest quarter?",
               "Compare NVDA and AMD revenue growth over the last 4 quarters",
               "What does Tesla say about tariffs in its risk factors?",
               "Why did Intel's gross margin change in its latest quarter?"]
    p1, p2 = st.columns([4, 1])
    preset = p1.selectbox("Examples", presets, format_func=lambda x: x or "Pick an example or type below")
    question = st.text_input("Question", value=preset, key=f"q_{preset}")
    go = p2.button("Run", type="primary", use_container_width=True)
    if go and question:
        from agent import run
        with st.status("Running agent…", expanded=True) as status:
            try:
                r = run(question)
                status.update(label=f"Done · route={r['plan']['route']}", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Failed", state="error")
                st.error(f"{type(e).__name__}: {e}")
                st.stop()
        st.session_state.last_answer = r
    r = st.session_state.get("last_answer")
    if r:
        left, right = st.columns([3, 2])
        with left:
            st.markdown("##### Answer")
            st.markdown(r["answer"])
            if r["sources"]:
                st.markdown("##### Sources")
                for s in r["sources"]:
                    with st.expander(f"[{s['n']}] {s['ticker']} · {s['form']} {s['period']} · {s['section']}"):
                        body = s["text"].split("\n", 1)[1] if s["text"].startswith("[") else s["text"]
                        st.markdown(f'<div class="excerpt">{body}</div>', unsafe_allow_html=True)
                        st.markdown(f"[Open filing on EDGAR ↗]({s['url']})")
        with right:
            st.markdown("##### Trace")
            st.markdown('<div class="trace">' + "\n".join(f"{t:6.1f}s  {step:<7} {detail}"
                                                         for step, detail, t in r["trace"]) + "</div>",
                        unsafe_allow_html=True)
            st.markdown(f'<div class="trace">reason: {r["plan"]["reason"]}</div>', unsafe_allow_html=True)
            if r["sql"]:
                st.code(r["sql"], language="sql")
                st.dataframe(r["table"], use_container_width=True, hide_index=True)
